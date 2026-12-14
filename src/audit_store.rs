//! Persistent, append-only audit records (JSON Lines).
//!
//! Privacy: by default (`Privacy::Hashed`) a record keeps the SHA-256 of the input text and of
//! each claim, the decisions, scores and evidence identifiers, but no submitted text. Evidence
//! passages come from the configured public corpus and are referenced by id and sentence index.
//! `Privacy::Full` also stores the input and claim texts; use it only for data you may retain.
use crate::pipeline::{Source, TextAudit};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Privacy {
    Hashed,
    Full,
}

pub fn sha256(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

pub struct AuditStore {
    path: PathBuf,
    privacy: Privacy,
    lock: Mutex<()>,
}

impl AuditStore {
    pub fn new(path: PathBuf, privacy: Privacy) -> Self {
        Self {
            path,
            privacy,
            lock: Mutex::new(()),
        }
    }

    /// Builds the stored record for an audit (respecting the privacy mode) and appends it.
    pub fn append(
        &self,
        id: &str,
        created_at: &str,
        input: &str,
        audit: &TextAudit,
    ) -> Result<serde_json::Value, String> {
        let claims: Vec<serde_json::Value> = audit
            .claims
            .iter()
            .map(|c| {
                let mut v = serde_json::json!({
                    "claim_sha256": sha256(&c.claim),
                    "source_index": c.source_index,
                    "status": c.status,
                    "decision": c.decision,
                    "confidence": c.confidence,
                    "max_support": c.max_support,
                    "max_contradiction": c.max_contradiction,
                    "evidence": c.evidence.iter().map(|e| serde_json::json!({
                        // A page found by searching for the claim can reveal it, so its address is hashed too.
                        "document_id": if audit.source == Source::Web && self.privacy == Privacy::Hashed {
                            format!("sha256:{}", sha256(&e.document_id))
                        } else {
                            e.document_id.clone()
                        },
                        "sentences": e.sentences.iter().map(|s| s.index).collect::<Vec<_>>(),
                        "relevance": e.sentences.iter().map(|s| s.relevance).collect::<Vec<_>>(),
                        "label": e.label,
                        "probabilities": e.probabilities,
                    })).collect::<Vec<_>>(),
                });
                if self.privacy == Privacy::Full {
                    v["claim"] = serde_json::json!(c.claim);
                    v["reason"] = serde_json::json!(c.reason);
                }
                v
            })
            .collect();
        let mut record = serde_json::json!({
            "id": id,
            "created_at": created_at,
            "privacy": self.privacy,
            "input_sha256": sha256(input),
            "input_chars": input.chars().count(),
            "source": audit.source,
            "policy_version": audit.policy_version,
            "models": audit.models,
            "decision": audit.decision,
            "claims": claims,
            "timings": audit.timings,
        });
        if self.privacy == Privacy::Full {
            record["input"] = serde_json::json!(input);
        }
        self.write(&record)?;
        Ok(record)
    }

    /// Record of a groundedness check: decisions, scores and evidence positions; texts only in `full` mode.
    pub fn append_check(
        &self,
        id: &str,
        created_at: &str,
        answer: &str,
        documents: &[crate::grounding::InputDocument],
        result: &crate::grounding::CheckResult,
    ) -> Result<serde_json::Value, String> {
        let full = self.privacy == Privacy::Full;
        let sentences: Vec<serde_json::Value> = result
            .sentences
            .iter()
            .map(|s| {
                let mut v = serde_json::json!({
                    "index": s.index, "start": s.start, "end": s.end, "text_sha256": sha256(&s.text),
                    "decision": s.decision, "score": s.score,
                    "evidence": s.evidence.iter().map(|e| serde_json::json!({
                        "document_id": e.document_id, "start": e.start, "end": e.end,
                    })).collect::<Vec<_>>(),
                });
                if full {
                    v["text"] = serde_json::json!(s.text);
                }
                v
            })
            .collect();
        let mut record = serde_json::json!({
            "id": id,
            "kind": "check",
            "created_at": created_at,
            "privacy": self.privacy,
            "answer_sha256": sha256(answer),
            "answer_chars": answer.chars().count(),
            "documents": documents.iter().map(|d| serde_json::json!({
                "id": d.id, "sha256": sha256(&d.text), "chars": d.text.chars().count(),
            })).collect::<Vec<_>>(),
            "policy_version": result.policy_version,
            "model": result.model,
            "decision": result.decision,
            "sentences": sentences,
            "timings": result.timings,
        });
        if full {
            record["answer"] = serde_json::json!(answer);
            record["document_texts"] =
                serde_json::json!(documents.iter().map(|d| &d.text).collect::<Vec<_>>());
        }
        self.write(&record)?;
        Ok(record)
    }

    fn write(&self, record: &serde_json::Value) -> Result<(), String> {
        let line = serde_json::to_string(record).map_err(|e| e.to_string())?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| "audit store lock poisoned".to_string())?;
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| format!("could not write audit record: {e}"))
    }

    /// Linear scan; adequate for the expected volume of a single-node deployment.
    pub fn get(&self, id: &str) -> Result<Option<serde_json::Value>, String> {
        let file = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| e.to_string())?;
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line)
                && v["id"] == id
            {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }
}

/// Record identifier: time-ordered prefix + hash, unique per call.
pub fn new_id(input: &str) -> (String, String) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let created_at = format_rfc3339(now.as_secs());
    let id = format!(
        "ag_{:x}_{}",
        now.as_millis(),
        &sha256(&format!("{}{}", now.as_nanos(), input))[..10]
    );
    (id, created_at)
}

/// UTC RFC 3339 without a date dependency (civil-from-days algorithm).
pub fn format_rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::Timings;
    use crate::policy::Decision;

    #[test]
    fn rfc3339_known_dates() {
        assert_eq!(format_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_rfc3339(1_765_411_200), "2025-12-11T00:00:00Z");
    }

    #[test]
    fn hashed_mode_stores_no_text_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuditStore::new(dir.path().join("audit.jsonl"), Privacy::Hashed);
        let audit = TextAudit {
            source: Source::Corpus,
            decision: Decision::NoCheckNeeded,
            reason: "x".into(),
            policy_version: "p".into(),
            models: vec![],
            claims: vec![],
            timings: Timings::default(),
        };
        store
            .append("ag_1", "2026-01-01T00:00:00Z", "my secret text", &audit)
            .unwrap();
        let raw = std::fs::read_to_string(dir.path().join("audit.jsonl")).unwrap();
        assert!(!raw.contains("secret"));
        assert!(raw.contains(&sha256("my secret text")));
        assert_eq!(
            store.get("ag_1").unwrap().unwrap()["decision"],
            "NO_CHECK_NEEDED"
        );
        assert!(store.get("missing").unwrap().is_none());
    }

    #[test]
    fn full_mode_stores_text() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuditStore::new(dir.path().join("a.jsonl"), Privacy::Full);
        let audit = TextAudit {
            source: Source::Corpus,
            decision: Decision::NoCheckNeeded,
            reason: "x".into(),
            policy_version: "p".into(),
            models: vec![],
            claims: vec![],
            timings: Timings::default(),
        };
        let rec = store.append("ag_2", "t", "visible text", &audit).unwrap();
        assert_eq!(rec["input"], "visible text");
    }
}
