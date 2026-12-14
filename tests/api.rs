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
    start_env(privacy, extra, &[])
}

fn start_env(privacy: &str, extra: &[&str], env: &[(&str, &str)]) -> Server {
    start_full(privacy, extra, env, true)
}

fn start_full(privacy: &str, extra: &[&str], env: &[(&str, &str)], stub: bool) -> Server {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("audit.jsonl");
    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_auditgate"))
        .env_remove("TAVILY_API_KEY")
        .env_remove("AUDITGATE_MODEL_SERVICE")
        .envs(env.iter().copied())
        .args(["serve", "--addr", &format!("127.0.0.1:{port}")])
        .args(if stub {
            &["--stub-models"][..]
        } else {
            &[][..]
        })
        .args([
            "--corpus",
            "examples/corpus.jsonl",
            "--policy",
            "config/policy.v2.json",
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
        serde_json::json!({"name": "corpus.jsonl", "documents": 4, "web_search": false})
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

fn post_as(base: &str, visitor: &str, body: serde_json::Value) -> (u16, serde_json::Value) {
    let r = reqwest::blocking::Client::new()
        .post(format!("{base}/v1/audit"))
        .header("x-forwarded-for", format!("{visitor}, 10.0.0.1"))
        .json(&body)
        .send()
        .unwrap();
    (r.status().as_u16(), r.json().unwrap())
}

#[test]
fn hourly_limits_apply_per_visitor_and_in_total() {
    let text =
        serde_json::json!({"text": "Uppsala University is the oldest university in Sweden."});
    let empty = serde_json::json!({"text": "  "});

    // Without --behind-proxy the forwarded header is ignored: both "visitors" are this machine.
    let direct = start_with("hashed", &["--visitor-checks-per-hour", "2"]);
    assert_eq!(post_as(&direct.base, "1.1.1.1", text.clone()).0, 200);
    assert_eq!(post_as(&direct.base, "2.2.2.2", text.clone()).0, 200);
    let (status, body) = post_as(&direct.base, "3.3.3.3", text.clone());
    assert_eq!(
        (status, body["error"].as_str()),
        (429, Some("rate_limited"))
    );

    // Behind a proxy each forwarded address has its own allowance; refused requests don't count.
    let proxied = start_with(
        "hashed",
        &["--visitor-checks-per-hour", "2", "--behind-proxy"],
    );
    assert_eq!(post_as(&proxied.base, "1.1.1.1", empty.clone()).0, 400);
    assert_eq!(post_as(&proxied.base, "1.1.1.1", text.clone()).0, 200);
    assert_eq!(post_as(&proxied.base, "1.1.1.1", text.clone()).0, 200);
    assert_eq!(post_as(&proxied.base, "1.1.1.1", text.clone()).0, 429);
    assert_eq!(post_as(&proxied.base, "2.2.2.2", text.clone()).0, 200);

    // The total cap holds whatever address a client claims.
    let total = start_with(
        "hashed",
        &["--total-checks-per-hour", "2", "--behind-proxy"],
    );
    assert_eq!(post_as(&total.base, "1.1.1.1", text.clone()).0, 200);
    assert_eq!(post_as(&total.base, "2.2.2.2", text.clone()).0, 200);
    let (status, body) = post_as(&total.base, "3.3.3.3", text.clone());
    assert_eq!(
        (status, body["error"].as_str()),
        (429, Some("rate_limited"))
    );
}

/// Fake search service: checks the key is sent as a header and answers every query with `reply`.
fn search_service(status: &'static str, reply: serde_json::Value) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let head = loop {
                let n = stream.read(&mut buf).unwrap();
                raw.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&raw).to_string();
                if let Some((head, body)) = text.split_once("\r\n\r\n")
                    && serde_json::from_str::<serde_json::Value>(body).is_ok()
                {
                    break head.to_lowercase();
                }
                assert!(n > 0);
            };
            assert!(head.contains("authorization: bearer test-key"));
            let reply = reply.to_string();
            write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
        }
    });
    url
}

const PAGE: &str = "https://example.org/great-wall";

fn web_server(status: &'static str) -> Server {
    let reply = serde_json::json!({"results": [{"url": PAGE, "title": "Great Wall", "score": 0.9,
        "content": "The Great Wall of China is not visible from the Moon. [...] It is long."}]});
    start_env(
        "hashed",
        &["--web-search-url", &search_service(status, reply)],
        &[("TAVILY_API_KEY", "test-key")],
    )
}

#[test]
fn web_search_is_off_without_a_key() {
    let s = start("hashed");
    let (status, body) = post(
        &s.base,
        serde_json::json!({"text": "The moon is made of cheese.", "source": "web"}),
    );
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("web_search_disabled"))
    );
}

#[test]
fn web_audit_links_its_sources_and_stores_no_address() {
    let s = web_server("200 OK");
    let text = "The Great Wall of China is visible from the Moon.";
    let (status, body) = post(&s.base, serde_json::json!({"text": text, "source": "web"}));
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["source"], "web");
    assert_eq!(body["decision"], "BLOCK");
    assert_eq!(body["claims"][0]["evidence"][0]["document_id"], PAGE);
    let raw = std::fs::read_to_string(&s.log).unwrap();
    assert!(raw.contains("\"source\":\"web\"") && !raw.contains("example.org"));
    // The corpus stays the default, also when a key is set.
    let (_, body) = post(&s.base, serde_json::json!({ "text": text }));
    assert_eq!(body["source"], "corpus");
}

#[test]
fn web_search_failures_and_long_texts_give_no_decision() {
    let s = web_server("401 Unauthorized");
    let (status, body) = post(
        &s.base,
        serde_json::json!({"text": "The moon is made of cheese.", "source": "web"}),
    );
    assert_eq!(
        (status, body["error"].as_str()),
        (502, Some("web_search_failed"))
    );
    assert!(!body.to_string().contains("test-key"));
    let (status, body) = post(
        &s.base,
        serde_json::json!({"text": "The moon is made of cheese. ".repeat(11), "source": "web"}),
    );
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("too_many_claims"))
    );
}

fn upload(base: &str, name: &str, bytes: Vec<u8>) -> (u16, serde_json::Value) {
    upload_to(&format!("{base}/v1/document"), name, bytes)
}

fn upload_to(url: &str, name: &str, bytes: Vec<u8>) -> (u16, serde_json::Value) {
    // The multipart body is built by hand to avoid another reqwest feature.
    let mut body = format!(
        "--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n\r\n"
    )
    .into_bytes();
    body.extend(bytes);
    body.extend(b"\r\n--B--\r\n");
    let r = reqwest::blocking::Client::new()
        .post(url)
        .header("Content-Type", "multipart/form-data; boundary=B")
        .body(body)
        .send()
        .unwrap();
    (r.status().as_u16(), r.json().unwrap())
}

fn docx(paragraphs: &[&str]) -> Vec<u8> {
    use std::io::Write;
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    zip.start_file("word/document.xml", zip::write::FileOptions::default())
        .unwrap();
    let body: String = paragraphs
        .iter()
        .map(|p| format!("<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"))
        .collect();
    write!(
        zip,
        "<w:document xmlns:w=\"w\"><w:body>{body}</w:body></w:document>"
    )
    .unwrap();
    zip.finish().unwrap().into_inner()
}

#[test]
fn uploaded_documents_become_text() {
    let s = start("hashed");
    let (status, body) = upload(
        &s.base,
        "note.txt",
        b"One line\r\nwrapped.\r\n\r\nSecond.".to_vec(),
    );
    assert_eq!(
        (status, body["text"].as_str()),
        (200, Some("One line wrapped.\nSecond."))
    );
    let (status, body) = upload(
        &s.base,
        "Report.DOCX",
        docx(&["First claim.", "Second claim."]),
    );
    assert_eq!(
        (status, body["text"].as_str()),
        (200, Some("First claim.\nSecond claim."))
    );
    let (status, body) = upload(&s.base, "long.md", "word ".repeat(2000).into_bytes());
    assert_eq!((status, body["truncated"].as_bool()), (200, Some(true)));
    assert_eq!(body["text"].as_str().unwrap().chars().count(), 4000);
    assert!(!s.log.exists(), "reading a document stores nothing");
}

#[test]
fn evidence_documents_keep_up_to_the_check_limit() {
    let s = start("hashed");
    let url = format!("{}/v1/document?purpose=evidence", s.base);
    let (status, body) = upload_to(&url, "long.md", "word ".repeat(2000).into_bytes());
    assert_eq!((status, body["truncated"].as_bool()), (200, Some(false)));
    assert_eq!(body["text"].as_str().unwrap().chars().count(), 9999);
    let (_, body) = upload_to(&url, "huge.txt", "word ".repeat(30_000).into_bytes());
    assert_eq!(body["truncated"].as_bool(), Some(true));
    assert_eq!(body["text"].as_str().unwrap().chars().count(), 100_000);
}

#[test]
fn unreadable_documents_are_refused_and_the_server_survives() {
    let s = start("hashed");
    for (name, bytes) in [
        ("a.exe", b"x".to_vec()),
        ("a.txt", vec![0xff, 0xfe]),
        ("a.txt", b"  ".to_vec()),
        ("a.pdf", b"%PDF-1.4 broken".to_vec()),
        ("a.docx", b"not a zip".to_vec()),
    ] {
        let (status, body) = upload(&s.base, name, bytes);
        assert_eq!(
            (status, body["error"].as_str()),
            (422, Some("unreadable_document")),
            "{name}: {body}"
        );
    }
    let (status, body) = upload(&s.base, "big.txt", vec![b'a'; 10 * 1024 * 1024 + 1]);
    assert_eq!(
        (status, body["error"].as_str()),
        (413, Some("file_too_large"))
    );
    assert_eq!(upload(&s.base, "ok.txt", b"Fine.".to_vec()).0, 200);
}

// ---------------------------------------------------------------- POST /v1/check

fn check(base: &str, body: serde_json::Value) -> (u16, serde_json::Value) {
    let r = reqwest::blocking::Client::new()
        .post(format!("{base}/v1/check"))
        .json(&body)
        .send()
        .unwrap();
    (r.status().as_u16(), r.json().unwrap())
}

fn chars(text: &str, start: &serde_json::Value, end: &serde_json::Value) -> String {
    let (a, z) = (
        start.as_u64().unwrap() as usize,
        end.as_u64().unwrap() as usize,
    );
    text.chars().skip(a).take(z - a).collect()
}

#[test]
fn check_marks_sentences_with_evidence_offsets() {
    let s = start("hashed");
    let doc = "Le café ouvre à neuf heures. The library opens at nine on weekdays.";
    let answer = "The library opens at nine on weekdays. The cafe sells pizza daily.";
    let (status, b) = check(
        &s.base,
        serde_json::json!({"documents": [{"text": doc}], "answer": answer}),
    );
    assert_eq!(status, 200, "{b}");
    assert_eq!(b["decision"], "BLOCK");
    assert_eq!(b["sentences"][0]["decision"], "ALLOW");
    assert_eq!(b["sentences"][1]["decision"], "BLOCK");
    assert_eq!(
        chars(
            answer,
            &b["sentences"][1]["start"],
            &b["sentences"][1]["end"]
        ),
        "The cafe sells pizza daily."
    );
    let e = &b["sentences"][0]["evidence"][0];
    assert_eq!(e["document_id"], "doc-1");
    assert_eq!(
        chars(doc, &e["start"], &e["end"]),
        e["text"].as_str().unwrap()
    );
    assert_eq!(b["stored"], true);
    let stored = std::fs::read_to_string(&s.log).unwrap();
    assert!(stored.contains(b["id"].as_str().unwrap()));
    assert!(!stored.contains("library") && !stored.contains("pizza"));
}

#[test]
fn check_refuses_bad_input() {
    let s = start("hashed");
    let doc = serde_json::json!([{"text": "The library opens at nine."}]);
    let cases = [
        (
            serde_json::json!({"documents": doc, "answer": "  "}),
            400,
            "empty_answer",
        ),
        (
            serde_json::json!({"documents": [{"text": " \n "}], "answer": "It opens at nine."}),
            400,
            "empty_documents",
        ),
        (
            serde_json::json!({"documents": [], "answer": "It opens at nine."}),
            400,
            "empty_documents",
        ),
        (
            serde_json::json!({"documents": vec![serde_json::json!({"text": "x"}); 21], "answer": "It opens at nine."}),
            400,
            "too_many_documents",
        ),
        (
            serde_json::json!({"documents": [{"text": "a".repeat(100_001)}], "answer": "It opens at nine."}),
            413,
            "documents_too_long",
        ),
        (
            serde_json::json!({"documents": doc, "answer": "b".repeat(4001)}),
            413,
            "text_too_long",
        ),
        (
            serde_json::json!({"documents": doc, "answer": "Go now. ".repeat(31)}),
            400,
            "too_many_sentences",
        ),
        (
            serde_json::json!({"answer": "It opens at nine."}),
            400,
            "invalid_request",
        ),
    ];
    for (body, status, code) in cases {
        let (st, b) = check(&s.base, body);
        assert_eq!((st, b["error"].as_str()), (status, Some(code)), "{b}");
    }
}

#[test]
fn check_and_audit_share_the_hourly_limit() {
    let s = start_with("hashed", &["--visitor-checks-per-hour", "2"]);
    let body = serde_json::json!({"documents": [{"text": "The library opens at nine."}], "answer": "The library opens at nine."});
    assert_eq!(
        post(
            &s.base,
            serde_json::json!({"text": "Uppsala University is old."})
        )
        .0,
        200
    );
    assert_eq!(check(&s.base, body.clone()).0, 200);
    let (st, b) = check(&s.base, body);
    assert_eq!((st, b["error"].as_str()), (429, Some("rate_limited")));
}

#[test]
fn check_without_model_service_is_503() {
    // Port 9 (discard) has no listener here; a second free_port() could equal the server's own port.
    let dead = "http://127.0.0.1:9".to_string();
    let s = start_full("hashed", &["--model-service", &dead], &[], false);
    let (st, b) = check(
        &s.base,
        serde_json::json!({"documents": [{"text": "The library opens at nine."}], "answer": "The library opens at nine."}),
    );
    assert_eq!(
        (st, b["error"].as_str()),
        (503, Some("model_service_unavailable")),
        "{b}"
    );
    assert!(b.get("sentences").is_none());
}

#[test]
fn check_claims_cli_scores_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.jsonl");
    let output = dir.path().join("out.jsonl");
    std::fs::write(
        &input,
        "{\"id\": \"a\", \"document\": \"The library opens at nine.\", \"claim\": \"The library opens at nine.\"}\n\
         {\"id\": \"b\", \"document\": \"The library opens at nine.\", \"claim\": \"Cats eat fish daily.\"}\n",
    )
    .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_auditgate"))
        .args(["check-claims", "--stub-models", "--input"])
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success());
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        (rows[0]["id"].as_str(), rows[1]["id"].as_str()),
        (Some("a"), Some("b"))
    );
    let (a, b) = (
        rows[0]["score"].as_f64().unwrap(),
        rows[1]["score"].as_f64().unwrap(),
    );
    assert!(a > 0.5 && b < 0.5 && (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
}

#[test]
fn check_offsets_index_the_answer_as_sent() {
    let s = start("hashed");
    let answer = "\n\n  The library opens at nine on weekdays.";
    let (status, b) = check(
        &s.base,
        serde_json::json!({"documents": [{"text": "The library opens at nine on weekdays."}], "answer": answer}),
    );
    assert_eq!(status, 200, "{b}");
    let s0 = &b["sentences"][0];
    assert_eq!(
        chars(answer, &s0["start"], &s0["end"]),
        "The library opens at nine on weekdays."
    );
}

#[test]
fn check_refuses_answers_without_word_spaces() {
    let s = start("hashed");
    let answer =
        "员工每年有二十五天带薪年假。未使用的假期可以全部结转到下一年。请至少提前四周申请。";
    let (status, b) = check(
        &s.base,
        serde_json::json!({"documents": [{"text": "员工每年有二十五天带薪年假。"}], "answer": answer}),
    );
    assert_eq!(status, 422, "{b}");
    assert_eq!(b["error"], "unsupported_text", "{b}");
    // Short answers with nothing to check are still fine.
    let (status, b) = check(
        &s.base,
        serde_json::json!({"documents": [{"text": "Anything."}], "answer": "Yes. Sure."}),
    );
    assert_eq!(status, 200, "{b}");
}
