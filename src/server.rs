//! HTTP API (see docs/API.md) and the demo page.
use crate::audit_store::{AuditStore, new_id};
use crate::grounding::{GroundingPolicy, InputDocument};
use crate::log;
use crate::models::HttpModels;
use crate::pipeline::{Engine, Source};
use axum::{
    Json, Router,
    extract::{
        ConnectInfo, DefaultBodyLimit, Multipart, Path, Query, State, multipart::MultipartRejection,
    },
    http::{HeaderMap, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use std::net::SocketAddr;
use std::sync::Arc;

pub const MAX_INPUT_CHARS: usize = 4000;
const MAX_DOCUMENTS: usize = 20;
const MAX_DOCUMENT_CHARS: usize = 100_000;
const MAX_ANSWER_SENTENCES: usize = 30;
const MAX_UPLOAD_BYTES: usize = 10 * 1024 * 1024;

pub struct AppState {
    pub engine: Engine,
    /// Policy of POST /v1/check.
    pub grounding: GroundingPolicy,
    pub store: Option<AuditStore>,
    pub model_service: Option<HttpModels>,
    /// File name of the evidence corpus, shown by the demo page.
    pub corpus: String,
    /// Audits allowed to run at once; further requests get 429 instead of queueing without bound.
    pub slots: Arc<tokio::sync::Semaphore>,
    /// Hourly limits on checks (off unless configured).
    pub limits: crate::limits::Limits,
    /// Trust X-Forwarded-For to tell visitors apart.
    pub behind_proxy: bool,
}

/// Who is asking, for the hourly limits: the first forwarded address behind a proxy, else the peer.
fn visitor(state: &AppState, peer: SocketAddr, headers: &HeaderMap) -> String {
    let forwarded = headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next())
        .map(str::trim)
        .filter(|v| !v.is_empty());
    match forwarded {
        Some(v) if state.behind_proxy => v.to_string(),
        _ => peer.ip().to_string(),
    }
}

#[derive(Deserialize)]
pub struct AuditRequest {
    pub text: String,
    #[serde(default)]
    pub source: Source,
}

fn error(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({ "error": code, "message": message.into() })),
    )
        .into_response()
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../demo/index.html")) }),
        )
        .route("/health", get(health))
        .route("/v1/policy", get(policy))
        .route("/v1/corpus", get(corpus))
        .route("/v1/audit", post(audit))
        .route("/v1/check", post(check))
        .route("/v1/grounding-policy", get(grounding_policy))
        .route(
            "/v1/document",
            post(document).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES + 64 * 1024)),
        )
        .route("/v1/audits/{id}", get(get_audit))
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let state2 = state.clone();
    let models =
        tokio::task::spawn_blocking(move || state2.model_service.as_ref().map(|m| m.health()))
            .await
            .ok()
            .flatten();
    match models {
        Some(Err(e)) => error(StatusCode::SERVICE_UNAVAILABLE, e.code, e.message),
        other => Json(serde_json::json!({
            "status": "ok",
            "policy_version": state.engine.policy.version,
            "model_service": other.and_then(|r| r.ok()),
            "audit_store": state.store.is_some(),
        }))
        .into_response(),
    }
}

async fn policy(State(state): State<Arc<AppState>>) -> Response {
    Json(&state.engine.policy).into_response()
}

async fn grounding_policy(State(state): State<Arc<AppState>>) -> Response {
    Json(&state.grounding).into_response()
}

#[derive(Deserialize)]
pub struct CheckDocument {
    pub id: Option<String>,
    pub title: Option<String>,
    pub text: String,
}

#[derive(Deserialize)]
pub struct CheckRequest {
    pub documents: Vec<CheckDocument>,
    pub answer: String,
}

/// An answer this long (non-space characters) with no checkable sentence is refused as `unsupported_text`.
const UNSUPPORTED_MIN_CHARS: usize = 20;

/// The request's documents with ids filled in, or the error to answer with.
#[allow(clippy::result_large_err)] // the error is the finished response
fn check_input(request: CheckRequest) -> Result<(Vec<InputDocument>, String), Response> {
    // Offsets in the response index the answer exactly as sent, so it is not trimmed.
    let answer = request.answer;
    if answer.trim().is_empty() {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "empty_answer",
            "The answer is empty.",
        ));
    }
    if request.documents.len() > MAX_DOCUMENTS {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "too_many_documents",
            format!("Send at most {MAX_DOCUMENTS} documents."),
        ));
    }
    if request.documents.iter().all(|d| d.text.trim().is_empty()) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "empty_documents",
            "Add at least one document with text to check the answer against.",
        ));
    }
    let total: usize = request
        .documents
        .iter()
        .map(|d| d.text.chars().count())
        .sum();
    if total > MAX_DOCUMENT_CHARS {
        return Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "documents_too_long",
            format!("The documents together are longer than {MAX_DOCUMENT_CHARS} characters."),
        ));
    }
    if answer.chars().count() > MAX_INPUT_CHARS {
        return Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "text_too_long",
            format!("The answer is longer than {MAX_INPUT_CHARS} characters."),
        ));
    }
    let spans = crate::grounding::sentence_spans(&answer);
    if spans.len() > MAX_ANSWER_SENTENCES {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "too_many_sentences",
            format!(
                "The answer has more than {MAX_ANSWER_SENTENCES} sentences. Check it in parts."
            ),
        ));
    }
    // Text without spaces between words (Chinese, Japanese, Thai) would come back as one skipped "sentence" and a
    // silent NO_CHECK_NEEDED: refuse it instead. Short answers like "Yes. Sure." still pass.
    let checkable = spans
        .iter()
        .any(|s| s.text.split_whitespace().count() >= crate::grounding::MIN_WORDS);
    let visible = answer.chars().filter(|c| !c.is_whitespace()).count();
    if !checkable && visible >= UNSUPPORTED_MIN_CHARS {
        return Err(error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unsupported_text",
            "No sentence of the answer could be checked. AuditGate checks English text, with spaces between words.",
        ));
    }
    let documents = request
        .documents
        .into_iter()
        .enumerate()
        .map(|(i, d)| InputDocument {
            id: d
                .id
                .filter(|x| !x.trim().is_empty())
                .unwrap_or_else(|| format!("doc-{}", i + 1)),
            title: d.title,
            text: d.text,
        })
        .collect();
    Ok((documents, answer))
}

/// Groundedness of an AI answer against the documents it was given (docs/API.md).
async fn check(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Result<Json<CheckRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(request)) = body else {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected JSON: {\"documents\": [{\"text\": \"...\"}], \"answer\": \"...\"}",
        );
    };
    let (documents, answer) = match check_input(request) {
        Ok(input) => input,
        Err(response) => return response,
    };
    let Ok(permit) = state.slots.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Other texts are being checked right now. Try again in a few seconds.",
        );
    };
    if let Err(response) = take_limit(&state, peer, &headers) {
        return response;
    }
    let worker = state.clone();
    let (docs, text) = (documents.clone(), answer.clone());
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        crate::grounding::check(
            worker.engine.models.as_ref(),
            &worker.grounding,
            &docs,
            &text,
        )
    })
    .await;
    let result = match result {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            log::event(
                "error",
                "check_failed",
                serde_json::json!({ "code": e.code, "message": e.message }),
            );
            let status = if e.code == "model_service_unavailable" {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::BAD_GATEWAY
            };
            return error(status, e.code, e.message);
        }
        Err(e) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                e.to_string(),
            );
        }
    };
    let fingerprint: String = std::iter::once(answer.as_str())
        .chain(documents.iter().map(|d| d.text.as_str()))
        .collect::<Vec<_>>()
        .join("\u{1f}");
    let (id, created_at) = new_id(&fingerprint);
    let mut stored = false;
    if let Some(store) = &state.store {
        match store.append_check(&id, &created_at, &answer, &documents, &result) {
            Ok(_) => stored = true,
            Err(e) => log::event(
                "error",
                "audit_store_failed",
                serde_json::json!({ "id": id, "message": e }),
            ),
        }
    }
    log::event(
        "info",
        "check",
        serde_json::json!({
            "id": id, "decision": result.decision, "sentences": result.sentences.len(), "documents": documents.len(),
            "policy": result.policy_version, "total_ms": result.timings.total_ms, "stored": stored,
        }),
    );
    let mut body = serde_json::to_value(&result).unwrap_or_default();
    body["id"] = serde_json::json!(id);
    body["created_at"] = serde_json::json!(created_at);
    body["stored"] = serde_json::json!(stored);
    ([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response()
}

/// Counts one check against the hourly limits, or the 429 to answer with.
#[allow(clippy::result_large_err)] // the error is the finished response
fn take_limit(state: &AppState, peer: SocketAddr, headers: &HeaderMap) -> Result<(), Response> {
    state
        .limits
        .take(&visitor(state, peer, headers))
        .map_err(|seconds| {
            let minutes = seconds.div_ceil(60);
            let mut response = error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                format!(
                    "This demo's hourly limit of checks is reached. Try again in {minutes} minutes."
                ),
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from(seconds));
            response
        })
}

async fn corpus(State(state): State<Arc<AppState>>) -> Response {
    Json(serde_json::json!({
        "name": state.corpus,
        "documents": state.engine.index.len(),
        "web_search": state.engine.web.is_some(),
    }))
    .into_response()
}

async fn audit(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Result<Json<AuditRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(request)) = body else {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected JSON: {\"text\": \"...\", \"source\": \"corpus\" or \"web\"}",
        );
    };
    let text = request.text.trim().to_string();
    if text.is_empty() {
        return error(StatusCode::BAD_REQUEST, "empty_text", "The text is empty.");
    }
    if text.chars().count() > MAX_INPUT_CHARS {
        return error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "text_too_long",
            format!("The text is longer than {MAX_INPUT_CHARS} characters."),
        );
    }
    let Ok(permit) = state.slots.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Other texts are being checked right now. Try again in a few seconds.",
        );
    };
    if let Err(response) = take_limit(&state, peer, &headers) {
        return response;
    }
    let source = request.source;
    let worker = state.clone();
    let input = text.clone();
    let result = tokio::task::spawn_blocking(move || {
        // Held until the work really ends, even if the client disconnects.
        let _permit = permit;
        worker.engine.audit_text(&input, source)
    })
    .await;
    let audit = match result {
        Ok(Ok(audit)) => audit,
        Ok(Err(e)) => {
            log::event(
                "error",
                "audit_failed",
                serde_json::json!({ "code": e.code, "message": e.message }),
            );
            let status = match e.code {
                "model_service_unavailable" => StatusCode::SERVICE_UNAVAILABLE,
                "web_search_disabled" | "too_many_claims" => StatusCode::BAD_REQUEST,
                _ => StatusCode::BAD_GATEWAY,
            };
            return error(status, e.code, e.message);
        }
        Err(e) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                e.to_string(),
            );
        }
    };
    let (id, created_at) = new_id(&text);
    let mut stored = false;
    if let Some(store) = &state.store {
        match store.append(&id, &created_at, &text, &audit) {
            Ok(_) => stored = true,
            Err(e) => log::event(
                "error",
                "audit_store_failed",
                serde_json::json!({ "id": id, "message": e }),
            ),
        }
    }
    log::event(
        "info",
        "audit",
        serde_json::json!({
            "id": id, "source": audit.source, "decision": audit.decision, "claims": audit.claims.len(),
            "policy": audit.policy_version, "total_ms": audit.timings.total_ms, "stored": stored,
        }),
    );
    let mut body = serde_json::to_value(&audit).unwrap_or_default();
    body["id"] = serde_json::json!(id);
    body["created_at"] = serde_json::json!(created_at);
    body["stored"] = serde_json::json!(stored);
    ([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response()
}

/// Extracts the text of an uploaded document. Nothing is checked or stored: the caller reviews the text
/// and sends it to /v1/audit.
#[derive(Deserialize)]
pub struct DocumentQuery {
    /// "evidence": a document to check an answer against, so up to the /v1/check limit is returned.
    purpose: Option<String>,
}

async fn document(
    State(state): State<Arc<AppState>>,
    Query(query): Query<DocumentQuery>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let invalid = |message: &str| error(StatusCode::BAD_REQUEST, "invalid_upload", message);
    let Ok(mut multipart) = multipart else {
        return invalid("Send the document as the form field \"file\".");
    };
    let field = match multipart.next_field().await {
        Ok(Some(field)) if field.name() == Some("file") => field,
        Ok(_) => return invalid("Send the document as the form field \"file\"."),
        Err(e) => return error(e.status(), "invalid_upload", e.body_text()),
    };
    let name = field.file_name().unwrap_or_default().to_string();
    let bytes = match field.bytes().await {
        Ok(bytes) if bytes.len() <= MAX_UPLOAD_BYTES => bytes,
        Err(e) if e.status() != StatusCode::PAYLOAD_TOO_LARGE => {
            return error(e.status(), "invalid_upload", e.body_text());
        }
        _ => {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "file_too_large",
                "The document is larger than 10 MB.",
            );
        }
    };
    let Ok(permit) = state.slots.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Other texts are being checked right now. Try again in a few seconds.",
        );
    };
    // A parser can panic on a malformed file; that surfaces here as a join error, not a crash.
    let parsed = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        crate::document::read_upload(&name, &bytes)
    })
    .await
    .unwrap_or_else(|_| Err("The document is damaged or uses an unsupported format.".into()));
    let text = match parsed {
        Ok(text) => text,
        Err(message) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "unreadable_document",
                message,
            );
        }
    };
    let characters = text.chars().count();
    let limit = if query.purpose.as_deref() == Some("evidence") {
        MAX_DOCUMENT_CHARS
    } else {
        MAX_INPUT_CHARS
    };
    let shown: String = text.chars().take(limit).collect();
    Json(serde_json::json!({
        "text": shown, "characters": characters, "truncated": characters > limit,
    }))
    .into_response()
}

async fn get_audit(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    let Some(store) = &state.store else {
        return error(
            StatusCode::NOT_FOUND,
            "audit_store_disabled",
            "This server does not keep audit records.",
        );
    };
    match store.get(&id) {
        Ok(Some(record)) => Json(record).into_response(),
        Ok(None) => error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("No audit record {id}."),
        ),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "audit_store_error", e),
    }
}
