/// Minimum share of a claim's content words a passage must contain to count as evidence.
const MIN_CLAIM_COVERAGE: f64 = 0.5;

/// Audits one claim against a local corpus: BM25 document search, best passage
/// per document, NLI verification of each passage, then the shared policy.
fn audit_claim_local(index: &bm25::BM25, claim: &str) -> AuditResult {
    let documents = index.search(claim, 5);
    let mut candidates = index.search_passages(claim, &documents, 3);

    // Relevance gate: BM25 also returns passages that share only common words, and
    // NLI labels unrelated text as "contradicted" with high confidence. Only passages
    // covering enough of the claim's content words are verified and can decide.
    candidates.retain(|c| {
        overlap::claim_coverage(claim, [c.passage.text.as_str()]) >= MIN_CLAIM_COVERAGE
    });

    if candidates.is_empty() {
        return AuditResult {
            decision: decision::AuditDecision {
                decision: "REVIEW".to_string(),
                reason: format!(
                    "No relevant evidence was found in the corpus (no passage covers at least {:.0}% of the claim's content words).",
                    MIN_CLAIM_COVERAGE * 100.0
                ),
            },
            evidence: Vec::new(),
            tacer_trace: Vec::new(),
        };
    }

    let texts: Vec<&str> = candidates.iter().map(|c| c.passage.text.as_str()).collect();
    let verification = verify(claim, texts);
    let decision = decision::decide(&verification.results);

    let evidence = candidates
        .iter()
        .zip(verification.results.iter())
        .map(|(candidate, result)| AuditEvidence {
            source_url: candidate.document.document_id.clone(),
            source_title: candidate.document.title.clone(),
            text: candidate.passage.text.clone(),
            relevance_score: candidate.passage_score,
            verification_label: result.label.clone(),
            verification_confidence: result.confidence,
        })
        .collect();

    AuditResult {
        decision,
        evidence,
        tacer_trace: Vec::new(),
    }
}

use crate::acquisition::{
    SearchProvider, SearchRequest, SourceFetcher, TavilySearchProvider, extract_passages,
    rank_passages,
};

use crate::corpus::load_corpus;
use crate::tacer::types::RetrievalAction;
use crate::tacer::{build_evidence_state, choose_action};
use crate::{bm25, decision, document, extraction, overlap};
use axum::{
    Json, Router,
    http::StatusCode,
    routing::{get, post},
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::io::Write;

// --------------------------------------------------
// Verifier data structures
// --------------------------------------------------

#[derive(Serialize)]
struct AuditEvidence {
    source_url: String,
    source_title: String,
    text: String,
    relevance_score: f64,
    verification_label: String,
    verification_confidence: f64,
}

#[derive(Serialize)]
struct AuditTacerStep {
    iteration: usize,
    candidate_count: usize,
    relevance_concentration: f64,
    claim_coverage: f64,
    source_diversity: f64,
    source_quality: f64,
    support_strength: f64,
    contradiction_strength: f64,
    evidence_conflict: f64,
    retrieval_novelty: f64,
    action: String,
}

struct AuditResult {
    decision: decision::AuditDecision,
    evidence: Vec<AuditEvidence>,
    tacer_trace: Vec<AuditTacerStep>,
}

#[derive(Serialize)]
struct VerificationInput<'a> {
    claim: &'a str,
    evidence: Vec<&'a str>,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
    message: String,
}

#[derive(Deserialize, Debug)]
pub struct VerificationResult {
    pub label: String,
    pub confidence: f64,
}

#[derive(Deserialize, Debug)]
struct VerificationResponse {
    results: Vec<VerificationResult>,
}

// --------------------------------------------------
// Batch verifier
// --------------------------------------------------

fn verify(claim: &str, evidence: Vec<&str>) -> VerificationResponse {
    let input = VerificationInput { claim, evidence };

    reqwest::blocking::Client::new()
        .post(format!("{}/verify", crate::models::service_url()))
        .json(&input)
        .send()
        .expect("Could not call verifier model service")
        .error_for_status()
        .expect("Verifier model service returned an error")
        .json::<VerificationResponse>()
        .expect("Could not parse verifier model service response")
}

// --------------------------------------------------
// Acquisition failure logging
// --------------------------------------------------

fn log_acquisition_failure(url: &str, title: &str, error: &str, iteration: usize, action: &str) {
    std::fs::create_dir_all("results").expect("Could not create results directory");

    let failure = serde_json::json!({
        "url": url,
        "title": title,
        "error": error,
        "iteration": iteration,
        "action": action,
    });

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("results/acquisition_failures.jsonl")
        .expect("Could not open acquisition failure log");

    writeln!(file, "{}", failure).expect("Could not write acquisition failure");
}

// --------------------------------------------------
// CLI
// --------------------------------------------------

#[derive(Parser)]
#[command(name = "auditgate")]
#[command(about = "Evidence-grounded claim auditing")]
pub struct Args {
    /// Claim to audit
    pub claim: String,

    /// Audit the input text against a local JSONL corpus with BM25 retrieval
    /// (reproducible, offline) instead of web search.
    #[arg(long)]
    pub corpus: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
pub(crate) struct ExtractedClaim {
    pub(crate) text: String,
    pub(crate) source_id: usize,
    pub(crate) source_text: String,
    page: Option<usize>,
    paragraph: Option<usize>,
    section: Option<String>,
    pub(crate) kind: ClaimKind,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub(crate) enum ClaimKind {
    Verifiable,
    NonVerifiable,
}

struct AuditedClaim {
    claim: ExtractedClaim,
    audit: Option<AuditResult>,
}

struct TextAuditResult {
    decision: String,
    reason: String,
    claims: Vec<AuditedClaim>,
}

#[derive(Deserialize)]
struct AuditRequest {
    claim: String,
}

#[derive(Serialize)]
struct AuditResponse {
    claim: String,
    decision: String,
    reason: String,
    evidence: Vec<AuditEvidence>,
    tacer_trace: Vec<AuditTacerStep>,
}

#[derive(Deserialize)]
struct TextAuditRequest {
    text: String,
}

#[derive(Serialize)]
struct AuditedClaimResponse {
    claim: String,
    source_id: usize,
    source_text: String,
    page: Option<usize>,
    paragraph: Option<usize>,
    section: Option<String>,
    decision: String,
    reason: String,
    evidence: Vec<AuditEvidence>,
    tacer_trace: Vec<AuditTacerStep>,
}

#[derive(Serialize)]
struct TextAuditResponse {
    decision: String,
    reason: String,
    claims: Vec<AuditedClaimResponse>,
}

// --------------------------------------------------
// Main AuditGate pipeline
// --------------------------------------------------

async fn health_live() -> &'static str {
    "ok"
}

async fn health_ready() -> StatusCode {
    if std::env::var("TAVILY_API_KEY").is_ok() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn audit_handler(
    Json(request): Json<AuditRequest>,
) -> Result<Json<AuditResponse>, (StatusCode, Json<ErrorResponse>)> {
    let claim = request.claim;
    let audit_claim_text = claim.clone();

    let audit_result = tokio::task::spawn_blocking(move || audit_claim(audit_claim_text))
        .await
        .map_err(|error| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: "audit_task_failed".to_string(),
                    message: error.to_string(),
                }),
            )
        })?;

    let audit_decision = audit_result.map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: "audit_failed".to_string(),
                message: error,
            }),
        )
    })?;

    Ok(Json(AuditResponse {
        claim,
        decision: audit_decision.decision.decision,
        reason: audit_decision.decision.reason,
        evidence: audit_decision.evidence,
        tacer_trace: audit_decision.tacer_trace,
    }))
}

async fn audit_text_handler(
    Json(request): Json<TextAuditRequest>,
) -> Result<Json<TextAuditResponse>, (StatusCode, Json<ErrorResponse>)> {
    let text = request.text;

    let audit_result = tokio::task::spawn_blocking(move || audit_text(&text))
        .await
        .map_err(|error| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: "audit_text_task_failed".to_string(),
                    message: error.to_string(),
                }),
            )
        })?;

    let text_audit = audit_result.map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: "audit_text_failed".to_string(),
                message: error,
            }),
        )
    })?;

    Ok(Json(text_audit_response(text_audit)))
}

async fn audit_document_handler(
    mut multipart: axum::extract::Multipart,
) -> Result<Json<TextAuditResponse>, (StatusCode, Json<ErrorResponse>)> {
    let field = multipart
        .next_field()
        .await
        .map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "invalid_upload".to_string(),
                    message: error.to_string(),
                }),
            )
        })?
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "missing_file".to_string(),
                    message: "Upload a file using the 'file' field.".to_string(),
                }),
            )
        })?;

    let filename = field.file_name().unwrap_or("").to_string();

    let valid_format = [".txt", ".md", ".pdf", ".docx"]
        .iter()
        .any(|extension| filename.to_ascii_lowercase().ends_with(extension));

    if field.name() != Some("file") || !valid_format {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "invalid_file".to_string(),
                message: "Expected a 'file' field containing TXT, MD, PDF, or DOCX.".to_string(),
            }),
        ));
    }

    let bytes = field.bytes().await.map_err(|error| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "invalid_upload".to_string(),
                message: error.to_string(),
            }),
        )
    })?;

    if bytes.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "empty_file".to_string(),
                message: "The uploaded file is empty.".to_string(),
            }),
        ));
    }

    let document = if filename.to_ascii_lowercase().ends_with(".txt")
        || filename.to_ascii_lowercase().ends_with(".md")
    {
        let text = String::from_utf8(bytes.to_vec()).map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "invalid_encoding".to_string(),
                    message: format!("Expected UTF-8 text: {error}"),
                }),
            )
        })?;

        if filename.to_ascii_lowercase().ends_with(".md") {
            document::parse_markdown(&filename, &text)
        } else {
            document::parse_text(&filename, &text)
        }
    } else {
        let is_pdf = filename.to_ascii_lowercase().ends_with(".pdf");

        let suffix = if is_pdf { ".pdf" } else { ".docx" };

        let mut temporary_file =
            tempfile::Builder::new()
                .suffix(suffix)
                .tempfile()
                .map_err(|error| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: "temporary_file_failed".to_string(),
                            message: error.to_string(),
                        }),
                    )
                })?;

        use std::io::Write;

        temporary_file.write_all(&bytes).map_err(|error| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: "temporary_file_failed".to_string(),
                    message: error.to_string(),
                }),
            )
        })?;

        let path = temporary_file.path().to_string_lossy().into_owned();

        let result = if is_pdf {
            document::parse_pdf(&filename, &path)
        } else {
            document::parse_docx(&filename, &path)
        };

        result.map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "document_parse_failed".to_string(),
                    message: error,
                }),
            )
        })?
    };

    let audit_result = tokio::task::spawn_blocking(move || {
        let claims = extract_claims_from_sources(document.sources)?;
        audit_extracted_claims(claims, &audit_claim)
    })
    .await
    .map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: "audit_task_failed".to_string(),
                message: error.to_string(),
            }),
        )
    })?;

    let text_audit = audit_result.map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: "document_audit_failed".to_string(),
                message: error,
            }),
        )
    })?;

    let claims = text_audit
        .claims
        .into_iter()
        .map(|audited_claim| {
            let claim = audited_claim.claim;

            match audited_claim.audit {
                Some(audit) => AuditedClaimResponse {
                    claim: claim.text,
                    source_id: claim.source_id,
                    source_text: claim.source_text,
                    page: claim.page,
                    paragraph: claim.paragraph,
                    section: claim.section,
                    decision: audit.decision.decision,
                    reason: audit.decision.reason,
                    evidence: audit.evidence,
                    tacer_trace: audit.tacer_trace,
                },
                None => AuditedClaimResponse {
                    claim: claim.text,
                    source_id: claim.source_id,
                    source_text: claim.source_text,
                    page: claim.page,
                    paragraph: claim.paragraph,
                    section: claim.section,
                    decision: "NO_CHECK_NEEDED".to_string(),
                    reason: "Claim was classified as non-verifiable.".to_string(),
                    evidence: Vec::new(),
                    tacer_trace: Vec::new(),
                },
            }
        })
        .collect();

    Ok(Json(TextAuditResponse {
        decision: text_audit.decision,
        reason: text_audit.reason,
        claims,
    }))
}

async fn run_server() {
    let app = Router::new()
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/v1/audit", post(audit_handler))
        .route("/v1/audit-text", post(audit_text_handler))
        .route(
            "/v1/audit-document",
            post(audit_document_handler)
                .layer(axum::extract::DefaultBodyLimit::max(10 * 1024 * 1024)),
        );

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000")
        .await
        .expect("Could not bind API server");

    println!("AuditGate API listening on http://0.0.0.0:3000");

    axum::serve(listener, app)
        .await
        .expect("AuditGate API server failed");
}

pub fn run(args: Args) {
    if args.claim.starts_with("extract:") {
        let text = args.claim.trim_start_matches("extract:").trim();

        match extract_claims(text) {
            Ok(claims) => {
                for (index, claim) in claims.iter().enumerate() {
                    println!(
                        "{}. [{:?}] {}\n   source_id: {}\n   source_text: {}",
                        index + 1,
                        claim.kind,
                        claim.text,
                        claim.source_id,
                        claim.source_text
                    );
                }
            }
            Err(error) => {
                eprintln!("Claim extraction failed: {}", error);
            }
        }

        return;
    }

    if args.claim.starts_with("document:") {
        let path = args.claim.trim_start_matches("document:").trim();

        let document = if path.ends_with(".pdf") {
            match document::parse_pdf(path, path) {
                Ok(document) => document,
                Err(error) => {
                    eprintln!("Could not parse document: {}", error);
                    std::process::exit(1);
                }
            }
        } else if path.ends_with(".docx") {
            match document::parse_docx(path, path) {
                Ok(document) => document,
                Err(error) => {
                    eprintln!("Could not parse document: {}", error);
                    std::process::exit(1);
                }
            }
        } else {
            let text = match std::fs::read_to_string(path) {
                Ok(text) => text,
                Err(error) => {
                    eprintln!("Could not read document: {}", error);
                    std::process::exit(1);
                }
            };

            if path.ends_with(".md") {
                document::parse_markdown(path, &text)
            } else {
                document::parse_text(path, &text)
            }
        };

        match extract_claims_from_sources(document.sources) {
            Ok(claims) => {
                for (index, claim) in claims.iter().enumerate() {
                    println!(
                        "{}. [{:?}] {}\n   source_id: {}\n   page: {:?}\n   paragraph: {:?}\n   section: {:?}\n   source_text: {}",
                        index + 1,
                        claim.kind,
                        claim.text,
                        claim.source_id,
                        claim.page,
                        claim.paragraph,
                        claim.section,
                        claim.source_text
                    );
                }
            }
            Err(error) => {
                eprintln!("Document claim extraction failed: {}", error);
            }
        }

        return;
    }

    if let Some(corpus) = args.corpus.as_deref() {
        let result = load_corpus(corpus).and_then(|documents| {
            let index = bm25::BM25::new(documents);
            audit_extracted_claims(extract_claims(&args.claim)?, &|claim| {
                Ok(audit_claim_local(&index, &claim))
            })
        });
        match result {
            Ok(audit) => println!(
                "{}",
                serde_json::to_string_pretty(&text_audit_response(audit)).unwrap()
            ),
            Err(error) => {
                eprintln!("Audit failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.claim == "serve" {
        let runtime = tokio::runtime::Runtime::new().expect("Could not create Tokio runtime");

        runtime.block_on(run_server());
        return;
    }

    let claim = args.claim;

    if let Err(error) = audit_claim(claim) {
        eprintln!("Audit failed: {}", error);
        std::process::exit(1);
    }
}

// V0 baseline only: sentence segmentation, not semantic claim extraction.
// This does not yet filter opinions/non-verifiable statements or decompose
// compound sentences into atomic claims.

pub(crate) fn extract_claims(text: &str) -> Result<Vec<ExtractedClaim>, String> {
    use extraction::SourceUnit;

    let sources = text
        .split_inclusive(['.', '!', '?'])
        .map(str::trim)
        .filter(|sentence| !sentence.is_empty())
        .enumerate()
        .map(|(id, sentence)| SourceUnit {
            id,
            text: sentence.to_string(),
            page: None,
            paragraph: Some(id),
            section: None,
        })
        .collect();

    extract_claims_from_sources(sources)
}

fn extract_claims_from_sources(
    sources: Vec<extraction::SourceUnit>,
) -> Result<Vec<ExtractedClaim>, String> {
    use extraction::{ClaimExtractor, ExtractionRequest, SemanticClaimKind, T5ClaimExtractor};

    let request = ExtractionRequest { sources };

    let extractor = T5ClaimExtractor;
    let semantic_claims = extractor.extract(&request)?;

    let claims = semantic_claims
        .into_iter()
        .map(|claim| {
            let source = request
                .sources
                .iter()
                .find(|source| source.id == claim.source_id);

            ExtractedClaim {
                text: claim.text,
                source_id: claim.source_id,
                source_text: source.map(|source| source.text.clone()).unwrap_or_default(),
                page: source.and_then(|source| source.page),
                paragraph: source.and_then(|source| source.paragraph),
                section: source.and_then(|source| source.section.clone()),
                kind: match claim.kind {
                    SemanticClaimKind::Verifiable => ClaimKind::Verifiable,
                    SemanticClaimKind::NonVerifiable => ClaimKind::NonVerifiable,
                },
            }
        })
        .collect();

    Ok(claims)
}

fn text_audit_response(text_audit: TextAuditResult) -> TextAuditResponse {
    let claims = text_audit
        .claims
        .into_iter()
        .map(|audited_claim| {
            let claim = audited_claim.claim;

            match audited_claim.audit {
                Some(audit) => AuditedClaimResponse {
                    claim: claim.text,
                    source_id: claim.source_id,
                    source_text: claim.source_text,
                    page: claim.page,
                    paragraph: claim.paragraph,
                    section: claim.section,
                    decision: audit.decision.decision,
                    reason: audit.decision.reason,
                    evidence: audit.evidence,
                    tacer_trace: audit.tacer_trace,
                },
                None => AuditedClaimResponse {
                    claim: claim.text,
                    source_id: claim.source_id,
                    source_text: claim.source_text,
                    page: claim.page,
                    paragraph: claim.paragraph,
                    section: claim.section,
                    decision: "NO_CHECK_NEEDED".to_string(),
                    reason: "Claim was classified as non-verifiable.".to_string(),
                    evidence: Vec::new(),
                    tacer_trace: Vec::new(),
                },
            }
        })
        .collect();

    TextAuditResponse {
        decision: text_audit.decision,
        reason: text_audit.reason,
        claims,
    }
}

fn audit_text(text: &str) -> Result<TextAuditResult, String> {
    audit_extracted_claims(extract_claims(text)?, &audit_claim)
}

fn audit_extracted_claims(
    extracted_claims: Vec<ExtractedClaim>,
    auditor: &dyn Fn(String) -> Result<AuditResult, String>,
) -> Result<TextAuditResult, String> {
    let mut audited_claims = Vec::new();

    for claim in extracted_claims {
        let audit = match claim.kind {
            ClaimKind::Verifiable => Some(auditor(claim.text.clone())?),
            ClaimKind::NonVerifiable => None,
        };

        audited_claims.push(AuditedClaim { claim, audit });
    }

    let has_block = audited_claims.iter().any(|claim| {
        claim
            .audit
            .as_ref()
            .is_some_and(|audit| audit.decision.decision == "BLOCK")
    });

    let has_review = audited_claims.iter().any(|claim| {
        claim
            .audit
            .as_ref()
            .is_some_and(|audit| audit.decision.decision == "REVIEW")
    });

    let has_audited_claims = audited_claims.iter().any(|claim| claim.audit.is_some());

    let (decision, reason) = if has_block {
        (
            "BLOCK".to_string(),
            "At least one verifiable claim is contradicted by the retrieved evidence.".to_string(),
        )
    } else if has_review {
        (
            "REVIEW".to_string(),
            "At least one verifiable claim requires further review.".to_string(),
        )
    } else if has_audited_claims {
        (
            "ALLOW".to_string(),
            "All verifiable claims are supported by the retrieved evidence.".to_string(),
        )
    } else {
        (
            "NO_CHECK_NEEDED".to_string(),
            "No verifiable claims were identified.".to_string(),
        )
    };

    Ok(TextAuditResult {
        decision,
        reason,
        claims: audited_claims,
    })
}
fn audit_claim(claim: String) -> Result<AuditResult, String> {
    // --------------------------------------------------
    // Online evidence discovery
    // --------------------------------------------------

    println!("\nONLINE EVIDENCE SEARCH");

    let search_provider = TavilySearchProvider::from_env()
        .map_err(|error| format!("Could not initialize search provider: {}", error))?;

    let search_request = SearchRequest {
        query: claim.clone(),
        limit: 5,
    };

    let search_results = search_provider
        .search(&search_request)
        .map_err(|error| format!("Online evidence search failed: {}", error))?;

    println!("Sources found: {}", search_results.len());

    // --------------------------------------------------
    // Fetch and extract real source evidence
    // --------------------------------------------------

    println!("\n================================");
    println!("ONLINE EVIDENCE ACQUISITION");
    println!("================================");

    let fetcher = SourceFetcher::new()
        .map_err(|error| format!("Could not initialize source fetcher: {}", error))?;

    let mut online_passages = Vec::new();

    for result in &search_results {
        match fetcher.fetch(result) {
            Ok(document) => match extract_passages(&document) {
                Ok(passages) => {
                    online_passages.extend(passages);
                }

                Err(error) => {
                    println!("Extraction skipped: {}", error);
                }
            },

            Err(error) => {
                println!("Fetch failed: {}", error);

                log_acquisition_failure(&result.url, &result.title, &error, 0, "InitialSearch");
            }
        }
    }

    println!(
        "\nTotal online evidence passages: {}",
        online_passages.len()
    );

    println!("\n================================");
    println!("ONLINE EVIDENCE RANKING");
    println!("================================");

    let ranked_online_passages = rank_passages(&claim, &online_passages)
        .map_err(|error| format!("Could not rank online evidence: {}", error))?;

    println!("Scored passages: {}", ranked_online_passages.len());

    const MAX_TACER_ITERATIONS: usize = 3;

    let mut tacer_trace: Vec<AuditTacerStep> = Vec::new();

    let mut final_online_passages = ranked_online_passages;
    let mut iteration = 0;
    let mut retrieval_novelty = 1.0;

    loop {
        println!("\nTACER — ITERATION {}", iteration);

        let semantic_evidence: Vec<&str> = final_online_passages
            .iter()
            .take(5)
            .map(|candidate| candidate.passage.text.as_str())
            .collect();

        let semantic_verification = verify(&claim, semantic_evidence);

        let support_strength = semantic_verification
            .results
            .iter()
            .filter(|result| result.label == "supported")
            .map(|result| result.confidence)
            .fold(0.0_f64, f64::max);

        let contradiction_strength = semantic_verification
            .results
            .iter()
            .filter(|result| result.label == "contradicted")
            .map(|result| result.confidence)
            .fold(0.0_f64, f64::max);

        let evidence_conflict = support_strength.min(contradiction_strength);

        let state = build_evidence_state(
            &claim,
            &final_online_passages,
            retrieval_novelty,
            support_strength,
            contradiction_strength,
            evidence_conflict,
            iteration,
        );

        println!("Candidates:              {}", state.candidate_count);

        println!(
            "Relevance concentration: {:.3}",
            state.relevance_concentration
        );

        println!("Claim coverage:           {:.3}", state.claim_coverage);

        println!("Source diversity:         {:.3}", state.source_diversity);
        println!("Source quality:           {:.3}", state.source_quality);
        println!("Support strength:         {:.3}", state.support_strength);
        println!(
            "Contradiction strength:   {:.3}",
            state.contradiction_strength
        );
        println!("Evidence conflict:        {:.3}", state.evidence_conflict);
        println!("Retrieval novelty:        {:.3}", state.retrieval_novelty);

        let action = choose_action(&state);

        tacer_trace.push(AuditTacerStep {
            iteration: state.iteration,
            candidate_count: state.candidate_count,
            relevance_concentration: state.relevance_concentration,
            claim_coverage: state.claim_coverage,
            source_diversity: state.source_diversity,
            source_quality: state.source_quality,
            support_strength: state.support_strength,
            contradiction_strength: state.contradiction_strength,
            evidence_conflict: state.evidence_conflict,
            retrieval_novelty: state.retrieval_novelty,
            action: format!("{:?}", action),
        });

        println!("TACER action:             {:?}", action);

        if action == RetrievalAction::Abstain {
            println!("TACER stopping: further evidence acquisition has diminishing returns.");
            break;
        }

        if iteration >= MAX_TACER_ITERATIONS - 1 {
            println!("TACER stopping: maximum acquisition iterations reached.");
            break;
        }

        if action != RetrievalAction::DiversifySources
            && action != RetrievalAction::ReformulateQuery
            && action != RetrievalAction::SeekComplementaryEvidence
            && action != RetrievalAction::SeekOpposingEvidence
            && action != RetrievalAction::SeekHigherQualityEvidence
        {
            println!(
                "TACER stopping: action {:?} is not yet implemented.",
                action
            );
            break;
        }
        // --------------------------------------------------
        // Diversify sources
        // --------------------------------------------------

        match action {
            RetrievalAction::DiversifySources => {
                println!("\nDIVERSIFY SOURCES");
            }

            RetrievalAction::ReformulateQuery => {
                println!("\nREFORMULATE QUERY");
            }

            RetrievalAction::SeekComplementaryEvidence => {
                println!("\nSEEK COMPLEMENTARY EVIDENCE");
            }

            RetrievalAction::SeekOpposingEvidence => {
                println!("\nSEEK OPPOSING EVIDENCE");
            }

            RetrievalAction::SeekHigherQualityEvidence => {
                println!("\nSEEK HIGHER QUALITY EVIDENCE");
            }

            _ => unreachable!(),
        }

        let acquisition_query = match action {
            RetrievalAction::DiversifySources => {
                format!(
                    "{} review evidence alternative sources independent studies",
                    claim
                )
            }

            RetrievalAction::ReformulateQuery => {
                format!("{} facts evidence explanation", claim)
            }

            RetrievalAction::SeekComplementaryEvidence => {
                format!(
                    "{} mechanism details missing evidence specific relationship",
                    claim
                )
            }

            RetrievalAction::SeekOpposingEvidence => {
                if state.support_strength > state.contradiction_strength {
                    format!(
                        "{} contrary evidence contradiction criticism evidence against",
                        claim
                    )
                } else {
                    format!("{} supporting evidence confirmation evidence for", claim)
                }
            }
            RetrievalAction::SeekHigherQualityEvidence => {
                format!(
                    "{} primary source official documentation peer reviewed research authoritative evidence",
                    claim
                )
            }

            _ => unreachable!(),
        };

        println!("Acquisition query: {}", acquisition_query);

        let diversified_request = SearchRequest {
            query: acquisition_query,
            limit: 5,
        };

        let diversified_results = search_provider
            .search(&diversified_request)
            .map_err(|error| format!("Diversified search failed: {}", error))?;

        let existing_urls: std::collections::HashSet<String> = final_online_passages
            .iter()
            .map(|candidate| candidate.passage.source_url.clone())
            .collect();

        let new_results: Vec<_> = diversified_results
            .into_iter()
            .filter(|result| !existing_urls.contains(&result.url))
            .collect();

        println!("New diversified sources: {}", new_results.len());

        if new_results.is_empty() {
            println!("TACER stopping: diversification found no new sources.");
            break;
        }

        println!("\nDIVERSIFIED EVIDENCE ACQUISITION");

        let mut diversified_passages = Vec::new();

        for result in &new_results {
            match fetcher.fetch(result) {
                Ok(document) => match extract_passages(&document) {
                    Ok(passages) => {
                        diversified_passages.extend(passages);
                    }

                    Err(error) => {
                        println!("Extraction failed: {}", error);
                    }
                },

                Err(error) => {
                    println!("Fetch failed: {}", error);

                    log_acquisition_failure(
                        &result.url,
                        &result.title,
                        &error,
                        iteration + 1,
                        &format!("{:?}", action),
                    );
                }
            }
        }

        println!(
            "\nNew diversified evidence passages: {}",
            diversified_passages.len()
        );

        if diversified_passages.is_empty() {
            retrieval_novelty = 0.0;
            iteration += 1;

            println!("Retrieval novelty:       {:.3}", retrieval_novelty);
            continue;
        }

        let new_passage_count = diversified_passages.len();

        online_passages.extend(diversified_passages);

        retrieval_novelty = new_passage_count as f64 / online_passages.len() as f64;

        println!("Total evidence passages: {}", online_passages.len());

        println!("Retrieval novelty:       {:.3}", retrieval_novelty);

        iteration += 1;

        println!("\nEVIDENCE RERANKING — ITERATION {}", iteration);

        final_online_passages = rank_passages(&claim, &online_passages)
            .map_err(|error| format!("Could not rerank diversified evidence: {}", error))?;
    }
    // --------------------------------------------------
    // Evidence currently passed to verifier
    // --------------------------------------------------
    //
    // IMPORTANT:
    // We deliberately preserve the existing behavior
    // for this experiment. TACER is not controlling
    // evidence selection yet.
    // --------------------------------------------------

    let evidence: Vec<&str> = final_online_passages
        .iter()
        .take(10)
        .map(|candidate| candidate.passage.text.as_str())
        .collect();

    // --------------------------------------------------
    // Batch verification
    // --------------------------------------------------

    let verification = verify(&claim, evidence);

    // --------------------------------------------------
    // Display evidence + verification
    // --------------------------------------------------

    println!("\nEVIDENCE VERIFICATION");

    for (index, (candidate, result)) in final_online_passages
        .iter()
        .take(10)
        .zip(verification.results.iter())
        .enumerate()
    {
        println!("\n--------------------------------");

        println!("{}. {}", index + 1, candidate.passage.source_title);

        println!("URL: {}", candidate.passage.source_url);

        println!("Relevance: {:.3}", candidate.relevance_score);

        println!("{}", candidate.passage.text);

        println!("→ {} ({:.3})", result.label, result.confidence);
    }

    let audit_evidence: Vec<AuditEvidence> = final_online_passages
        .iter()
        .take(10)
        .zip(verification.results.iter())
        .map(|(candidate, result)| AuditEvidence {
            source_url: candidate.passage.source_url.clone(),
            source_title: candidate.passage.source_title.clone(),
            text: candidate.passage.text.clone(),
            relevance_score: candidate.relevance_score,
            verification_label: result.label.clone(),
            verification_confidence: result.confidence,
        })
        .collect();

    // --------------------------------------------------
    // AuditGate decision
    // --------------------------------------------------

    let audit_decision = decision::decide(&verification.results);

    println!("\n================================");
    println!("AUDITGATE DECISION");
    println!("================================");

    println!("Decision: {}", audit_decision.decision);

    println!("Reason: {}", audit_decision.reason);

    Ok(AuditResult {
        decision: audit_decision,
        evidence: audit_evidence,
        tacer_trace,
    })
}
