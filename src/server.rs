//! HTTP API (see docs/API.md) and the demo page.
use crate::audit_store::{AuditStore, new_id};
use crate::log;
use crate::models::HttpModels;
use crate::pipeline::Engine;
use axum::{
    Json, Router,
    extract::{Path, State},
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use std::sync::Arc;

pub const MAX_INPUT_CHARS: usize = 4000;

pub struct AppState {
    pub engine: Engine,
    pub store: Option<AuditStore>,
    pub model_service: Option<HttpModels>,
    /// File name of the evidence corpus, shown by the demo page.
    pub corpus: String,
    /// Audits allowed to run at once; further requests get 429 instead of queueing without bound.
    pub slots: Arc<tokio::sync::Semaphore>,
}

#[derive(Deserialize)]
pub struct AuditRequest {
    pub text: String,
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

async fn corpus(State(state): State<Arc<AppState>>) -> Response {
    Json(serde_json::json!({ "name": state.corpus, "documents": state.engine.index.len() }))
        .into_response()
}

async fn audit(
    State(state): State<Arc<AppState>>,
    body: Result<Json<AuditRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(request)) = body else {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Expected JSON: {\"text\": \"...\"}",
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
    let worker = state.clone();
    let input = text.clone();
    let result = tokio::task::spawn_blocking(move || {
        // Held until the work really ends, even if the client disconnects.
        let _permit = permit;
        worker.engine.audit_text(&input)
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
            "id": id, "decision": audit.decision, "claims": audit.claims.len(),
            "policy": audit.policy_version, "total_ms": audit.timings.total_ms, "stored": stored,
        }),
    );
    let mut body = serde_json::to_value(&audit).unwrap_or_default();
    body["id"] = serde_json::json!(id);
    body["created_at"] = serde_json::json!(created_at);
    body["stored"] = serde_json::json!(stored);
    ([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response()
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
