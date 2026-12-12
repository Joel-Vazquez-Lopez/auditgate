//! The v1 audit pipeline:
//! text → claims → BM25 documents → sentence relevance gate → verification (calibrated)
//!      → evidence-aware decision → structured result with provenance.
use crate::bm25::BM25;
use crate::corpus::Document;
use crate::models::{ModelError, ModelInfo, Models};
use crate::policy::{
    self, ClaimDecision, Decision, ExtractionMode, Policy, RelevanceMethod, Status,
};
use crate::web::{MAX_WEB_CLAIMS, WebSearch};
use serde::Serialize;
use std::time::Instant;

#[derive(Serialize, Debug, Clone)]
pub struct EvidenceSentence {
    pub index: usize,
    pub text: String,
    pub relevance: f64,
}

#[derive(Serialize, Debug, Clone)]
pub struct Probabilities {
    pub supported: f64,
    pub contradicted: f64,
    pub insufficient_evidence: f64,
}

#[derive(Serialize, Debug, Clone)]
pub struct EvidenceDocument {
    pub document_id: String,
    pub title: String,
    /// 1-based rank among retrieved documents.
    pub rank: usize,
    /// BM25 score, or the search service's own score for web evidence.
    pub bm25_score: f64,
    /// Sentences that passed the relevance gate, in document order: the verified premise.
    pub sentences: Vec<EvidenceSentence>,
    pub label: &'static str,
    pub probabilities: Probabilities,
    /// Raw verifier logits (kept so that decisions can be replayed with another policy).
    pub logits: [f64; 3],
}

#[derive(Serialize, Debug, Clone)]
pub struct RejectedSentence {
    pub document_id: String,
    pub index: usize,
    pub text: String,
    pub relevance: f64,
}

#[derive(Serialize, Debug, Clone)]
pub struct ClaimAudit {
    pub claim: String,
    /// Index of the input sentence the claim came from, and that sentence.
    pub source_index: usize,
    pub source_text: String,
    pub verifiable: bool,
    pub status: Status,
    pub decision: Decision,
    pub reason: String,
    pub confidence: Option<f64>,
    pub max_support: f64,
    pub max_contradiction: f64,
    pub documents_retrieved: usize,
    pub sentences_scored: usize,
    pub evidence: Vec<EvidenceDocument>,
    /// The most relevant sentences that did *not* pass the gate (explains abstentions).
    pub rejected: Vec<RejectedSentence>,
}

#[derive(Serialize, Debug, Clone, Default)]
pub struct Timings {
    pub extraction_ms: u128,
    pub retrieval_ms: u128,
    pub relevance_ms: u128,
    pub verification_ms: u128,
    pub total_ms: u128,
}

#[derive(Serialize, Debug, Clone)]
pub struct TextAudit {
    /// Where the evidence came from.
    pub source: Source,
    pub decision: Decision,
    pub reason: String,
    pub policy_version: String,
    pub models: Vec<ModelInfo>,
    pub claims: Vec<ClaimAudit>,
    pub timings: Timings,
}

/// Evidence source of an audit. Only `Corpus` is reproducible and evaluated.
#[derive(Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Corpus,
    Web,
}

pub struct Claim {
    pub text: String,
    pub source_index: usize,
    pub source_text: String,
    pub verifiable: bool,
}

pub struct Engine {
    pub index: BM25,
    pub policy: Policy,
    pub models: Box<dyn Models>,
    /// Present only when a search key is configured.
    pub web: Option<WebSearch>,
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        current.push(c);
        let end =
            matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if end || c == '\n' {
            if !current.trim().is_empty() {
                out.push(current.trim().to_string());
            }
            current.clear();
        }
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
    out
}

impl Engine {
    pub fn extract(&self, text: &str) -> Result<Vec<Claim>, ModelError> {
        match self.policy.extraction {
            ExtractionMode::Sentences => Ok(split_sentences(text)
                .into_iter()
                .enumerate()
                .map(|(i, s)| Claim {
                    text: s.clone(),
                    source_index: i,
                    source_text: s,
                    verifiable: true,
                })
                .collect()),
            ExtractionMode::Model => crate::legacy::extract_claims(text)
                .map(|claims| {
                    claims
                        .into_iter()
                        .map(|c| Claim {
                            verifiable: c.kind == crate::legacy::ClaimKind::Verifiable,
                            text: c.text,
                            source_index: c.source_id,
                            source_text: c.source_text,
                        })
                        .collect()
                })
                .map_err(|e| ModelError {
                    code: "extraction_failed",
                    message: e,
                }),
        }
    }

    /// Audits one claim (used directly by the batch evaluation command).
    pub fn audit_claim(
        &self,
        claim: &Claim,
        source: Source,
        timings: &mut Timings,
        models_used: &mut Vec<ModelInfo>,
    ) -> Result<ClaimAudit, ModelError> {
        if !claim.verifiable {
            return Ok(ClaimAudit {
                claim: claim.text.clone(),
                source_index: claim.source_index,
                source_text: claim.source_text.clone(),
                verifiable: false,
                status: Status::NonVerifiable,
                decision: Decision::NoCheckNeeded,
                reason: "Not a checkable factual statement (opinion, question or instruction)."
                    .into(),
                confidence: None,
                max_support: 0.0,
                max_contradiction: 0.0,
                documents_retrieved: 0,
                sentences_scored: 0,
                evidence: Vec::new(),
                rejected: Vec::new(),
            });
        }
        let p = &self.policy;

        let t = Instant::now();
        let k = p.retrieval.top_documents;
        let web_documents;
        let documents: Vec<(&Document, f64)> = match source {
            Source::Corpus => self.index.search(&claim.text, k),
            Source::Web => {
                web_documents = self.web()?.search(&claim.text, k)?;
                web_documents.iter().map(|(d, s)| (d, *s)).collect()
            }
        };
        timings.retrieval_ms += t.elapsed().as_millis();

        // Every sentence of every retrieved document is a candidate.
        let candidates: Vec<(usize, usize)> = documents
            .iter()
            .enumerate()
            .flat_map(|(d, (doc, _))| (0..doc.passages.len()).map(move |s| (d, s)))
            .collect();
        let texts: Vec<String> = candidates
            .iter()
            .map(|&(d, s)| documents[d].0.passages[s].text.clone())
            .collect();

        let t = Instant::now();
        let scores = match p.relevance.method {
            RelevanceMethod::Lexical => texts
                .iter()
                .map(|s| crate::overlap::claim_coverage(&claim.text, [s.as_str()]))
                .collect(),
            RelevanceMethod::Model => {
                let (scores, info) =
                    self.models
                        .relevance(&p.relevance.model, &claim.text, &texts)?;
                note_model(models_used, info);
                scores
            }
        };
        timings.relevance_ms += t.elapsed().as_millis();

        // Per document: the most relevant sentences above the threshold, restored to document order.
        let mut per_doc: Vec<Vec<EvidenceSentence>> = vec![Vec::new(); documents.len()];
        let mut rejected = Vec::new();
        for (k, &(d, s)) in candidates.iter().enumerate() {
            let sentence = EvidenceSentence {
                index: s,
                text: texts[k].clone(),
                relevance: scores[k],
            };
            if scores[k] >= p.relevance.threshold {
                per_doc[d].push(sentence);
            } else {
                rejected.push(RejectedSentence {
                    document_id: documents[d].0.document_id.clone(),
                    index: s,
                    text: texts[k].clone(),
                    relevance: scores[k],
                });
            }
        }
        for sentences in per_doc.iter_mut() {
            sentences.sort_by(|a, b| b.relevance.total_cmp(&a.relevance));
            sentences.truncate(p.relevance.max_sentences_per_document);
            sentences.sort_by_key(|s| s.index);
        }
        rejected.sort_by(|a, b| b.relevance.total_cmp(&a.relevance));
        rejected.truncate(3);

        let relevant: Vec<usize> = (0..documents.len())
            .filter(|&d| !per_doc[d].is_empty())
            .collect();
        let premises: Vec<String> = relevant
            .iter()
            .map(|&d| {
                per_doc[d]
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();

        let t = Instant::now();
        let (logits, info) = self
            .models
            .verify(&p.verification.model, &claim.text, &premises)?;
        timings.verification_ms += t.elapsed().as_millis();
        if !premises.is_empty() {
            note_model(models_used, info);
        }
        if logits.len() != premises.len() {
            return Err(ModelError {
                code: "model_service_bad_response",
                message: "verifier returned a different number of results".into(),
            });
        }

        let mut evidence = Vec::new();
        let mut probabilities = Vec::new();
        for (i, &d) in relevant.iter().enumerate() {
            let probs = policy::softmax(logits[i], p.verification.temperature);
            probabilities.push(probs);
            let best = (0..3)
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                .unwrap();
            evidence.push(EvidenceDocument {
                document_id: documents[d].0.document_id.clone(),
                title: documents[d].0.title.clone(),
                rank: d + 1,
                bm25_score: documents[d].1,
                sentences: std::mem::take(&mut per_doc[d]),
                label: policy::CLASSES[best],
                probabilities: Probabilities {
                    supported: probs[0],
                    contradicted: probs[1],
                    insufficient_evidence: probs[2],
                },
                logits: logits[i],
            });
        }

        let ClaimDecision {
            status,
            decision,
            reason,
            confidence,
            max_support,
            max_contradiction,
        } = policy::decide(&probabilities, &p.decision);
        Ok(ClaimAudit {
            claim: claim.text.clone(),
            source_index: claim.source_index,
            source_text: claim.source_text.clone(),
            verifiable: true,
            status,
            decision,
            reason,
            confidence,
            max_support,
            max_contradiction,
            documents_retrieved: documents.len(),
            sentences_scored: texts.len(),
            evidence,
            rejected,
        })
    }

    fn web(&self) -> Result<&WebSearch, ModelError> {
        self.web.as_ref().ok_or_else(|| ModelError {
            code: "web_search_disabled",
            message: "This server has no web search key.".into(),
        })
    }

    pub fn audit_text(&self, text: &str, source: Source) -> Result<TextAudit, ModelError> {
        let start = Instant::now();
        let mut timings = Timings::default();
        let mut models_used = Vec::new();

        let t = Instant::now();
        let claims = self.extract(text)?;
        timings.extraction_ms = t.elapsed().as_millis();
        if source == Source::Web {
            self.web()?;
            let n = claims.iter().filter(|c| c.verifiable).count();
            if n > MAX_WEB_CLAIMS {
                return Err(ModelError {
                    code: "too_many_claims",
                    message: format!(
                        "This text has {n} claims. A web check covers at most {MAX_WEB_CLAIMS} at a time, so split the text."
                    ),
                });
            }
        }

        let audits = claims
            .iter()
            .map(|c| self.audit_claim(c, source, &mut timings, &mut models_used))
            .collect::<Result<Vec<_>, _>>()?;
        let decision = policy::overall(&audits.iter().map(|a| a.decision).collect::<Vec<_>>());
        let reason = summarise(&audits, decision);
        timings.total_ms = start.elapsed().as_millis();
        Ok(TextAudit {
            source,
            decision,
            reason,
            policy_version: self.policy.version.clone(),
            models: models_used,
            claims: audits,
            timings,
        })
    }
}

fn note_model(models: &mut Vec<ModelInfo>, info: ModelInfo) {
    if !info.name.is_empty() && !models.iter().any(|m| m.name == info.name) {
        models.push(info);
    }
}

fn summarise(audits: &[ClaimAudit], decision: Decision) -> String {
    let count = |s: Status| audits.iter().filter(|a| a.status == s).count();
    let checked = audits.iter().filter(|a| a.verifiable).count();
    match decision {
        Decision::NoCheckNeeded => "No checkable factual claims were found.".into(),
        Decision::Allow => {
            format!("All {checked} checkable claim(s) are supported by relevant evidence.")
        }
        Decision::Block => format!(
            "{} claim(s) are contradicted by relevant evidence.",
            count(Status::Contradicted)
        ),
        Decision::Review => {
            let mut parts = Vec::new();
            for (status, label) in [
                (Status::InsufficientEvidence, "lack sufficient evidence"),
                (Status::Conflicting, "have conflicting evidence"),
            ] {
                let n = count(status);
                if n > 0 {
                    parts.push(format!("{n} claim(s) {label}"));
                }
            }
            format!("Needs human review: {}.", parts.join(" and "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{Document, Passage};
    use crate::models::StubModels;

    fn engine() -> Engine {
        let doc = |id: &str, sentences: &[&str]| Document {
            document_id: id.into(),
            title: id.into(),
            passages: sentences
                .iter()
                .map(|s| Passage {
                    text: s.to_string(),
                })
                .collect(),
        };
        let mut policy: Policy =
            serde_json::from_str(include_str!("../config/policy.v2.json")).unwrap();
        policy.extraction = ExtractionMode::Sentences;
        policy.relevance.method = RelevanceMethod::Model; // stub relevance = lexical coverage
        policy.relevance.threshold = 0.5;
        policy.verification.temperature = 1.0;
        policy.decision.support_threshold = 0.9;
        policy.decision.contradiction_threshold = 0.9;
        Engine {
            index: BM25::new(vec![
                doc(
                    "uppsala",
                    &[
                        "Uppsala University is the oldest university in Sweden.",
                        "It was founded in 1477.",
                    ],
                ),
                doc(
                    "water",
                    &["Pure water does not boil at 50 degrees Celsius at sea level."],
                ),
                doc("eiffel", &["The Eiffel Tower is in Paris."]),
            ]),
            policy,
            models: Box::new(StubModels),
            web: None,
        }
    }

    #[test]
    fn sentence_splitting_keeps_decimals() {
        assert_eq!(
            split_sentences("Pi is 3.14 roughly. Next one!\nThird"),
            vec!["Pi is 3.14 roughly.", "Next one!", "Third"]
        );
    }

    #[test]
    fn supported_claim_is_allowed_with_provenance() {
        let r = engine()
            .audit_text(
                "Uppsala University is the oldest university in Sweden.",
                Source::Corpus,
            )
            .unwrap();
        assert_eq!(r.decision, Decision::Allow);
        let c = &r.claims[0];
        assert_eq!(c.status, Status::Supported);
        assert_eq!(c.evidence[0].document_id, "uppsala");
        assert_eq!(c.evidence[0].sentences[0].index, 0);
    }

    #[test]
    fn contradicted_claim_is_blocked() {
        let r = engine()
            .audit_text(
                "Pure water boils at 50 degrees Celsius at sea level.",
                Source::Corpus,
            )
            .unwrap();
        assert_eq!(r.claims[0].status, Status::Contradicted);
        assert_eq!(r.decision, Decision::Block);
    }

    #[test]
    fn claim_without_relevant_evidence_is_review_and_explains_rejections() {
        let r = engine()
            .audit_text(
                "The Great Wall of China is visible from the Moon.",
                Source::Corpus,
            )
            .unwrap();
        let c = &r.claims[0];
        assert_eq!(
            (c.status, c.decision),
            (Status::InsufficientEvidence, Decision::Review)
        );
        assert!(c.evidence.is_empty());
    }

    #[test]
    fn mixed_text_takes_most_severe_decision() {
        let r = engine()
            .audit_text("Uppsala University is the oldest university in Sweden. Pure water boils at 50 degrees Celsius at sea level.", Source::Corpus)
            .unwrap();
        assert_eq!(r.claims.len(), 2);
        assert_eq!(r.decision, Decision::Block);
        assert!(r.reason.contains("contradicted"));
    }
}
