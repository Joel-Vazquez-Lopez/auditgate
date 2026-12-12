//! Model inference interface. The Rust core never loads models itself: it calls the local
//! model service (model_service/app.py) over HTTP. `StubModels` is a deterministic, model-free
//! implementation used by unit and integration tests.
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Duration;

static SERVICE_URL: OnceLock<String> = OnceLock::new();

/// Base URL of the model service for code that does not hold an `HttpModels` (claim extraction).
pub fn service_url() -> &'static str {
    SERVICE_URL
        .get()
        .map(String::as_str)
        .unwrap_or("http://127.0.0.1:8001")
}

pub fn set_service_url(url: &str) {
    let _ = SERVICE_URL.set(url.trim_end_matches('/').to_string());
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelError {
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelInfo {
    pub name: String,
    pub revision: String,
}

pub trait Models: Send + Sync {
    /// Relevance score of each passage for the claim (higher is more relevant).
    fn relevance(
        &self,
        model: &str,
        claim: &str,
        passages: &[String],
    ) -> Result<(Vec<f64>, ModelInfo), ModelError>;
    /// Verifier logits per premise in policy::CLASSES order.
    fn verify(
        &self,
        model: &str,
        claim: &str,
        premises: &[String],
    ) -> Result<(Vec<[f64; 3]>, ModelInfo), ModelError>;
}

pub struct HttpModels {
    base_url: String,
    client: reqwest::blocking::Client,
}

#[derive(Deserialize)]
struct RelevanceResponse {
    scores: Vec<f64>,
    model: ModelInfo,
}

#[derive(Deserialize)]
struct VerifyResponse {
    logits: Vec<[Option<f64>; 3]>,
    model: ModelInfo,
}

impl HttpModels {
    pub fn new(base_url: &str) -> Self {
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("HTTP client");
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            client,
        }
    }

    fn post<T: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: serde_json::Value,
    ) -> Result<T, ModelError> {
        let url = format!("{}{}", self.base_url, path);
        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .map_err(|e| ModelError {
                code: "model_service_unavailable",
                message: format!("could not reach the model service at {url}: {e}"),
            })?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().unwrap_or_default();
            return Err(ModelError {
                code: "model_service_error",
                message: format!("{url} returned {status}: {text}"),
            });
        }
        response.json::<T>().map_err(|e| ModelError {
            code: "model_service_bad_response",
            message: format!("{url}: {e}"),
        })
    }

    pub fn health(&self) -> Result<serde_json::Value, ModelError> {
        let url = format!("{}/health", self.base_url);
        self.client
            .get(&url)
            .send()
            .and_then(|r| r.error_for_status())
            .and_then(|r| r.json())
            .map_err(|e| ModelError {
                code: "model_service_unavailable",
                message: format!("{url}: {e}"),
            })
    }
}

impl Models for HttpModels {
    fn relevance(
        &self,
        model: &str,
        claim: &str,
        passages: &[String],
    ) -> Result<(Vec<f64>, ModelInfo), ModelError> {
        if passages.is_empty() {
            return Ok((Vec::new(), ModelInfo::default()));
        }
        let r: RelevanceResponse = self.post(
            "/v1/relevance",
            serde_json::json!({ "model": model, "claim": claim, "passages": passages }),
        )?;
        Ok((r.scores, r.model))
    }

    fn verify(
        &self,
        model: &str,
        claim: &str,
        premises: &[String],
    ) -> Result<(Vec<[f64; 3]>, ModelInfo), ModelError> {
        if premises.is_empty() {
            return Ok((Vec::new(), ModelInfo::default()));
        }
        let r: VerifyResponse = self.post(
            "/v1/verify",
            serde_json::json!({ "model": model, "claim": claim, "premises": premises }),
        )?;
        // JSON has no -inf: a class the model cannot predict arrives as null.
        let logits = r
            .logits
            .into_iter()
            .map(|row| [0, 1, 2].map(|i| row[i].unwrap_or(f64::NEG_INFINITY)))
            .collect();
        Ok((logits, r.model))
    }
}

/// Deterministic test double: relevance = lexical coverage; verification by keywords.
pub struct StubModels;

impl Models for StubModels {
    fn relevance(
        &self,
        _model: &str,
        claim: &str,
        passages: &[String],
    ) -> Result<(Vec<f64>, ModelInfo), ModelError> {
        let scores = passages
            .iter()
            .map(|p| crate::overlap::claim_coverage(claim, [p.as_str()]))
            .collect();
        Ok((
            scores,
            ModelInfo {
                name: "stub-lexical".into(),
                revision: "test".into(),
            },
        ))
    }

    fn verify(
        &self,
        _model: &str,
        claim: &str,
        premises: &[String],
    ) -> Result<(Vec<[f64; 3]>, ModelInfo), ModelError> {
        let logits = premises
            .iter()
            .map(|p| {
                let p = p.to_lowercase();
                let negated = p.contains(" not ") || p.contains(" no ");
                let covered = crate::overlap::claim_coverage(claim, [p.as_str()]);
                if covered >= 0.5 && negated {
                    [0.0, 5.0, 0.0]
                } else if covered >= 0.5 {
                    [5.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 5.0]
                }
            })
            .collect();
        Ok((
            logits,
            ModelInfo {
                name: "stub-keywords".into(),
                revision: "test".into(),
            },
        ))
    }
}
