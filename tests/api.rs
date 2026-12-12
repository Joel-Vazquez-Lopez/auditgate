//! HTTP API integration tests: start the real binary with the deterministic stub models (no model
//! service, no downloads) and exercise every endpoint, including error paths and audit persistence.

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Server {
    child: Child,
    base: String,
    _dir: tempfile::TempDir,
    log: std::path::PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn start(privacy: &str) -> Server {
    start_with(privacy, &[])
}

fn start_with(privacy: &str, extra: &[&str]) -> Server {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("audit.jsonl");
    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_auditgate"))
        .args([
            "serve",
            "--stub-models",
            "--addr",
            &format!("127.0.0.1:{port}"),
        ])
        .args([
            "--corpus",
            "examples/corpus.jsonl",
            "--policy",
            "config/policy.v1.json",
        ])
        .args(["--audit-log", log.to_str().unwrap(), "--privacy", privacy])
        .args(extra)
        .stderr(Stdio::piped())
        .spawn()
        .expect("start auditgate");
    // Drain stderr (structured logs) so the child never blocks on a full pipe.
    let stderr = child.stderr.take().unwrap();
    std::thread::spawn(move || for _ in BufReader::new(stderr).lines() {});
    let base = format!("http://127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(20);
    while reqwest::blocking::get(format!("{base}/health")).is_err() {
        assert!(Instant::now() < deadline, "server did not start");
        std::thread::sleep(Duration::from_millis(100));
    }
    Server {
        child,
        base,
        _dir: dir,
        log,
    }
}

fn post(base: &str, body: serde_json::Value) -> (u16, serde_json::Value) {
    let r = reqwest::blocking::Client::new()
        .post(format!("{base}/v1/audit"))
        .json(&body)
        .send()
        .unwrap();
    (r.status().as_u16(), r.json().unwrap())
}

#[test]
fn health_and_policy() {
    let s = start("hashed");
    let h: serde_json::Value = reqwest::blocking::get(format!("{}/health", s.base))
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(h["status"], "ok");
    assert!(
        h["policy_version"]
            .as_str()
            .unwrap()
            .ends_with("+stub-models")
    );
    let p: serde_json::Value = reqwest::blocking::get(format!("{}/v1/policy", s.base))
        .unwrap()
        .json()
        .unwrap();
    assert!(p["decision"]["support_threshold"].is_number());
    let c: serde_json::Value = reqwest::blocking::get(format!("{}/v1/corpus", s.base))
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(
        c,
        serde_json::json!({"name": "corpus.jsonl", "documents": 4})
    );
}

#[test]
fn audit_returns_claims_with_provenance_and_is_stored_hashed() {
    let s = start("hashed");
    let text = "Uppsala University is the oldest university in Sweden. The moon is made of cheese.";
    let (status, body) = post(&s.base, serde_json::json!({ "text": text }));
    assert_eq!(status, 200, "{body}");
    assert!(
        ["ALLOW", "REVIEW", "BLOCK", "NO_CHECK_NEEDED"]
            .contains(&body["decision"].as_str().unwrap())
    );
    let claims = body["claims"].as_array().unwrap();
    assert_eq!(claims.len(), 2);
    for c in claims {
        assert!(c["status"].is_string() && c["decision"].is_string() && c["reason"].is_string());
        assert!(c["source_index"].is_number());
    }
    // The unsupported claim must never be blocked merely for lacking evidence.
    assert_ne!(claims[1]["decision"], "BLOCK");

    let id = body["id"].as_str().unwrap();
    let stored: serde_json::Value = reqwest::blocking::get(format!("{}/v1/audits/{id}", s.base))
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(stored["id"], id);
    let raw = std::fs::read_to_string(&s.log).unwrap();
    assert!(raw.contains("input_sha256"));
    assert!(
        !raw.contains("cheese"),
        "hashed mode must not store submitted text"
    );
}

#[test]
fn full_privacy_mode_stores_text() {
    let s = start("full");
    let (status, _) = post(
        &s.base,
        serde_json::json!({ "text": "The moon is made of cheese." }),
    );
    assert_eq!(status, 200);
    assert!(std::fs::read_to_string(&s.log).unwrap().contains("cheese"));
}

#[test]
fn errors_are_json_with_codes() {
    let s = start("hashed");
    let (status, body) = post(&s.base, serde_json::json!({ "text": "   " }));
    assert_eq!(
        (status, body["error"].as_str().unwrap()),
        (400, "empty_text")
    );
    let (status, body) = post(&s.base, serde_json::json!({ "text": "a".repeat(4001) }));
    assert_eq!(status, 413, "{body}");
    assert!(body["error"].is_string());
    let r = reqwest::blocking::get(format!("{}/v1/audits/ag_missing", s.base)).unwrap();
    assert_eq!(r.status().as_u16(), 404);
}

#[test]
fn requests_above_the_limit_are_refused_and_slots_are_released() {
    let text =
        serde_json::json!({"text": "Uppsala University is the oldest university in Sweden."});
    let full = start_with("hashed", &["--max-concurrent", "0"]);
    let (status, body) = post(&full.base, text.clone());
    assert_eq!((status, body["error"].as_str()), (429, Some("busy")));
    let one = start_with("hashed", &["--max-concurrent", "1"]);
    for _ in 0..3 {
        assert_eq!(post(&one.base, text.clone()).0, 200);
    }
}
