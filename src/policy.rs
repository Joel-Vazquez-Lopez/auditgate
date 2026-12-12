//! Versioned policy configuration and the evidence-aware decision rule.
//!
//! The decision rule is a pure function so that it can be unit-tested, replayed on cached
//! evidence and mirrored exactly by the evaluation scripts.
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Policy {
    /// Identifier recorded in every audit record, e.g. "policy-v1.0".
    pub version: String,
    pub extraction: ExtractionMode,
    pub retrieval: RetrievalConfig,
    pub relevance: RelevanceConfig,
    pub verification: VerificationConfig,
    pub decision: DecisionConfig,
    /// Free-text provenance: where the thresholds came from.
    #[serde(default)]
    pub notes: String,
}

#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionMode {
    /// Model-based atomic claim extraction (T5 + faithfulness gate + verifiability).
    Model,
    /// One claim per sentence; every sentence is treated as verifiable.
    Sentences,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct RetrievalConfig {
    pub top_documents: usize,
}

#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RelevanceMethod {
    /// Share of the claim's content words found in the sentence (V0.1 gate).
    Lexical,
    /// Score from the model service's relevance model (cross-encoder).
    Model,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct RelevanceConfig {
    pub method: RelevanceMethod,
    /// Model-service relevance model (for `method: model`).
    #[serde(default = "default_relevance_model")]
    pub model: String,
    /// A sentence counts as evidence when its relevance score is >= threshold.
    pub threshold: f64,
    /// At most this many sentences per document form the premise that is verified.
    pub max_sentences_per_document: usize,
}

fn default_relevance_model() -> String {
    "msmarco-minilm".into()
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct VerificationConfig {
    /// Verifier name known to the model service.
    pub model: String,
    /// Temperature applied to the verifier logits (fitted on the calibration split).
    pub temperature: f64,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct DecisionConfig {
    pub support_threshold: f64,
    pub contradiction_threshold: f64,
}

impl Policy {
    pub fn load(path: &str) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read policy {path}: {e}"))?;
        let policy: Policy =
            serde_json::from_str(&raw).map_err(|e| format!("invalid policy {path}: {e}"))?;
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> Result<(), String> {
        let d = &self.decision;
        let in_unit = |x: f64| (0.0..=1.0).contains(&x);
        if !in_unit(d.support_threshold) || !in_unit(d.contradiction_threshold) {
            return Err("decision thresholds must be in [0, 1]".into());
        }
        if d.support_threshold <= 0.5 || d.contradiction_threshold <= 0.5 {
            // Below 0.5 two classes could pass at once for the same evidence.
            return Err("decision thresholds must be > 0.5".into());
        }
        if self.verification.temperature <= 0.0 {
            return Err("verification temperature must be > 0".into());
        }
        if self.retrieval.top_documents == 0 || self.relevance.max_sentences_per_document == 0 {
            return Err(
                "retrieval.top_documents and relevance.max_sentences_per_document must be > 0"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Verifier output order used everywhere: [supported, contradicted, insufficient_evidence].
pub const CLASSES: [&str; 3] = ["supported", "contradicted", "insufficient_evidence"];

pub fn softmax(logits: [f64; 3], temperature: f64) -> [f64; 3] {
    let z: Vec<f64> = logits
        .iter()
        .map(|x| {
            if x.is_finite() {
                x / temperature
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let max = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    [e[0] / sum, e[1] / sum, e[2] / sum]
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Supported,
    Contradicted,
    Conflicting,
    InsufficientEvidence,
    NonVerifiable,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Decision {
    // Ordered by severity: the overall decision is the maximum over claims.
    NoCheckNeeded,
    Allow,
    Review,
    Block,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct ClaimDecision {
    pub status: Status,
    pub decision: Decision,
    pub reason: String,
    /// Probability behind the decision (support for ALLOW, contradiction for BLOCK); None for REVIEW.
    pub confidence: Option<f64>,
    pub max_support: f64,
    pub max_contradiction: f64,
}

/// Decides one verifiable claim from the calibrated probabilities of its *relevant* evidence.
///
/// Insufficient evidence never becomes BLOCK: BLOCK requires a relevant passage whose
/// contradiction probability reaches the threshold, and no passage reaching the support threshold.
pub fn decide(evidence: &[[f64; 3]], d: &DecisionConfig) -> ClaimDecision {
    let max_support = evidence.iter().map(|p| p[0]).fold(0.0, f64::max);
    let max_contradiction = evidence.iter().map(|p| p[1]).fold(0.0, f64::max);
    let supported = max_support >= d.support_threshold;
    let contradicted = max_contradiction >= d.contradiction_threshold;
    let make = |status, decision, reason: String, confidence| ClaimDecision {
        status,
        decision,
        reason,
        confidence,
        max_support,
        max_contradiction,
    };
    if evidence.is_empty() {
        return make(
            Status::InsufficientEvidence,
            Decision::Review,
            "No relevant evidence was retrieved, so the claim cannot be checked.".into(),
            None,
        );
    }
    match (supported, contradicted) {
        (true, true) => make(
            Status::Conflicting,
            Decision::Review,
            format!(
                "Relevant evidence both supports (p = {max_support:.2}) and contradicts (p = {max_contradiction:.2}) the claim."
            ),
            None,
        ),
        (true, false) => make(
            Status::Supported,
            Decision::Allow,
            format!(
                "Relevant evidence supports the claim (p = {max_support:.2} ≥ {:.2}).",
                d.support_threshold
            ),
            Some(max_support),
        ),
        (false, true) => make(
            Status::Contradicted,
            Decision::Block,
            format!(
                "Relevant evidence contradicts the claim (p = {max_contradiction:.2} ≥ {:.2}).",
                d.contradiction_threshold
            ),
            Some(max_contradiction),
        ),
        (false, false) => make(
            Status::InsufficientEvidence,
            Decision::Review,
            format!(
                "Relevant evidence was found but is not conclusive (support p = {max_support:.2}, contradiction p = {max_contradiction:.2}; thresholds {:.2} / {:.2}).",
                d.support_threshold, d.contradiction_threshold
            ),
            None,
        ),
    }
}

/// Overall decision for a text: the most severe claim decision.
pub fn overall(decisions: &[Decision]) -> Decision {
    decisions
        .iter()
        .copied()
        .max()
        .unwrap_or(Decision::NoCheckNeeded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> DecisionConfig {
        DecisionConfig {
            support_threshold: 0.9,
            contradiction_threshold: 0.9,
        }
    }

    #[test]
    fn no_evidence_is_review_not_block() {
        let d = decide(&[], &cfg());
        assert_eq!(
            (d.status, d.decision),
            (Status::InsufficientEvidence, Decision::Review)
        );
    }

    #[test]
    fn neutral_evidence_is_review() {
        let d = decide(&[[0.05, 0.05, 0.9], [0.3, 0.2, 0.5]], &cfg());
        assert_eq!(
            (d.status, d.decision),
            (Status::InsufficientEvidence, Decision::Review)
        );
        assert_eq!(d.confidence, None);
    }

    #[test]
    fn strong_support_allows() {
        let d = decide(&[[0.95, 0.01, 0.04], [0.1, 0.1, 0.8]], &cfg());
        assert_eq!((d.status, d.decision), (Status::Supported, Decision::Allow));
        assert_eq!(d.confidence, Some(0.95));
    }

    #[test]
    fn strong_contradiction_blocks() {
        let d = decide(&[[0.02, 0.97, 0.01]], &cfg());
        assert_eq!(
            (d.status, d.decision),
            (Status::Contradicted, Decision::Block)
        );
    }

    #[test]
    fn support_and_contradiction_is_conflicting_review() {
        let d = decide(&[[0.95, 0.0, 0.05], [0.0, 0.93, 0.07]], &cfg());
        assert_eq!(
            (d.status, d.decision),
            (Status::Conflicting, Decision::Review)
        );
    }

    #[test]
    fn thresholds_are_inclusive() {
        assert_eq!(
            decide(&[[0.9, 0.05, 0.05]], &cfg()).decision,
            Decision::Allow
        );
        assert_eq!(
            decide(&[[0.89, 0.05, 0.06]], &cfg()).decision,
            Decision::Review
        );
    }

    #[test]
    fn overall_takes_most_severe() {
        assert_eq!(
            overall(&[Decision::Allow, Decision::Review]),
            Decision::Review
        );
        assert_eq!(
            overall(&[Decision::Allow, Decision::Block, Decision::Review]),
            Decision::Block
        );
        assert_eq!(overall(&[]), Decision::NoCheckNeeded);
        assert_eq!(
            overall(&[Decision::NoCheckNeeded, Decision::Allow]),
            Decision::Allow
        );
    }

    #[test]
    fn softmax_handles_missing_class_and_temperature() {
        let p = softmax([2.0, 0.0, f64::NEG_INFINITY], 1.0);
        assert!((p[0] + p[1] - 1.0).abs() < 1e-12 && p[2] == 0.0);
        let sharp = softmax([2.0, 0.0, 0.0], 0.5);
        let soft = softmax([2.0, 0.0, 0.0], 2.0);
        assert!(sharp[0] > soft[0]);
    }

    #[test]
    fn policy_validation_rejects_unsafe_thresholds() {
        let mut p: Policy = serde_json::from_str(include_str!("../config/policy.v1.json")).unwrap();
        assert!(p.validate().is_ok());
        p.decision.contradiction_threshold = 0.4;
        assert!(p.validate().is_err());
    }
}
