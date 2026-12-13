# Groundedness checker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /v1/check` and a "Check an AI answer" demo mode that mark each sentence of an AI answer as backed / not supported / unsure by user-supplied documents, with our own verifier measured on LLM-AggreFact.

**Architecture:** A new Rust module `src/grounding.rs` (sentence offsets, chunking, scoring, decisions) uses the existing `Models` trait; the verifier keeps its 3-way NLI head and is fine-tuned with a binary loss on p(supported), so the model service needs only a per-model max length. A Python script trains on MiniCheck data; another runs LLM-AggreFact through the Rust CLI.

**Tech Stack:** Rust (axum 0.8, clap, serde), Python 3 (torch, transformers, pandas), static HTML demo.

**Spec:** `docs/superpowers/specs/2026-12-13-groundedness-checker-design.md`

## Global Constraints

- `/v1/audit`, its tests and `results/v1/*` stay unchanged.
- Base models only: `nli-generic` (`cross-encoder/nli-deberta-v3-base`), `nli-fact` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`); no ANLI training.
- Limits: 1–20 documents, ≤100,000 characters across documents, answer ≤4,000 characters and ≤30 sentences.
- Chunks: whole sentences up to 350 words, consecutive chunks overlap by one sentence; more than 8 chunks → verify only the top 8 by `msmarco-minilm`.
- Top-sentences method: top 5 sentences by `msmarco-minilm` across all documents, document order, one premise.
- Decision: `p >= t_high` ALLOW, `p <= t_low` BLOCK, else REVIEW; overall BLOCK > REVIEW > ALLOW; sentences under 3 words are `skipped`.
- LLM-AggreFact test is run once, after the winner and thresholds are committed; no per-dataset thresholds in the headline; data never committed.
- Hashed privacy by default; JSON errors with codes; `--stub-models` API tests; live-model tests `#[ignore]`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- Answer or documents with non-ASCII text (accents, emoji, CJK): offsets must index characters, not bytes, so highlights land on the right text.
- A document with no sentence end (one long line or a bulleted list without periods): chunking must still split it under 350 words.
- An answer sentence repeated verbatim twice: both get decisions and correct, distinct offsets.
- Documents all empty / whitespace: 400 `empty_documents`, not a 500 or an ALLOW.
- Model service down during `/v1/check`: 503 `model_service_unavailable` like `/v1/audit`, and no partial decision.

---

### Task 1: Sentences with offsets and chunks

**Files:**
- Create: `src/grounding.rs`
- Modify: `src/main.rs` (add `mod grounding;`)

**Interfaces:**
- Produces:
  - `pub struct Span { pub text: String, pub start: usize, pub end: usize }` (char offsets, `end` exclusive, `text` trimmed, offsets of the trimmed text)
  - `pub fn sentence_spans(text: &str) -> Vec<Span>` — same boundaries as `pipeline::split_sentences`, plus: a run longer than 120 words with no boundary is cut at the last whitespace before word 120.
  - `pub struct Chunk { pub document: usize, pub start: usize, pub end: usize, pub text: String }`
  - `pub fn chunks(doc_index: usize, text: &str, max_words: usize) -> Vec<Chunk>` — greedy whole sentences up to `max_words`; next chunk starts with the previous chunk's last sentence (unless the chunk had one sentence); `text` is the document slice `start..end`.

- [ ] **Step 1: Write failing tests in `src/grounding.rs` (`#[cfg(test)] mod tests`)**

```rust
#[test] fn spans_match_split_sentences_and_index_chars() {
    let t = "Café opens at 9. Ünïcode ✓ works!  Last";
    let s = sentence_spans(t);
    assert_eq!(s.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(), crate::pipeline::split_sentences(t));
    for x in &s { assert_eq!(t.chars().skip(x.start).take(x.end - x.start).collect::<String>(), x.text); }
}
#[test] fn repeated_sentences_get_distinct_offsets() {
    let s = sentence_spans("It rains. It rains.");
    assert_eq!((s[0].start, s[1].start), (0, 10));
}
#[test] fn long_runs_without_periods_are_cut() {
    let t = vec!["word"; 300].join(" ");
    assert!(sentence_spans(&t).iter().all(|x| x.text.split_whitespace().count() <= 120));
}
#[test] fn chunks_respect_size_and_overlap_one_sentence() {
    let t = (0..40).map(|i| format!("Sentence number {i} has six words.")).collect::<Vec<_>>().join(" ");
    let c = chunks(0, &t, 30);
    assert!(c.iter().all(|c| c.text.split_whitespace().count() <= 30));
    assert!(c.windows(2).all(|w| w[1].start < w[0].end)); // overlap
    assert_eq!(c.last().unwrap().end, t.chars().count());
}
```

- [ ] **Step 2:** `cargo test grounding` → FAIL (module missing).
- [ ] **Step 3:** Implement the four items above.
- [ ] **Step 4:** `cargo test grounding` → 4 passed; `cargo test` all green.
- [ ] **Step 5:** Commit `Grounding: sentence offsets and overlapping chunks`.

### Task 2: Grounding policy and the check

**Files:**
- Modify: `src/grounding.rs`, `src/policy.rs` (reuse `Decision`, `overall`)
- Create: `config/policy.grounding.v1.json` (placeholder values `t=0.5, t_low=0.3, t_high=0.7`, `"version": "grounding-v1.0-draft"`, `"verifier": "nli-generic"`, `"evidence": {"method": "chunks", "chunk_words": 350, "max_chunks": 8}`; replaced in Task 7)

**Interfaces:**
- Consumes: Task 1; `models::Models` (`relevance`, `verify` returning logits in `policy::CLASSES` order: supported, contradicted, insufficient).
- Produces:
  - `#[serde(tag = "method", rename_all = "snake_case")] pub enum EvidenceMethod { Chunks { chunk_words: usize, max_chunks: usize }, TopSentences { top: usize } }`
  - `pub struct GroundingPolicy { version, verifier: String, relevance: String /* default "msmarco-minilm" */, evidence: EvidenceMethod, t: f64, t_low: f64, t_high: f64, notes: Option<String> }` with `load(path) -> Result<Self, String>` and `validate()` (`0 <= t_low <= t_high <= 1`, `0<=t<=1`, sizes > 0).
  - `pub struct InputDocument { pub id: String, pub title: Option<String>, pub text: String }`
  - `pub struct Passage { pub document_id: String, pub text: String, pub start: usize, pub end: usize }`
  - `pub struct SentenceCheck { pub index: usize, pub text: String, pub start: usize, pub end: usize, pub decision: Option<Decision> /* None = skipped */, pub score: Option<f64>, pub evidence: Vec<Passage> }` serialized with `decision: "skipped"` when None.
  - `pub struct CheckResult { pub decision: Decision, pub sentences: Vec<SentenceCheck>, pub policy_version: String, pub model: ModelInfo, pub timings: CheckTimings { total_ms, verify_ms } }`
  - `pub fn p_supported(logits: [f64; 3]) -> f64` = softmax over the non-missing logits, index 0.
  - `pub fn score_claim(models: &dyn Models, policy: &GroundingPolicy, docs: &[InputDocument], claim: &str) -> Result<(f64, Vec<Passage>, ModelInfo), ModelError>` — the part shared by `/v1/check` and the benchmark CLI.
  - `pub fn check(models: &dyn Models, policy: &GroundingPolicy, docs: &[InputDocument], answer: &str) -> Result<CheckResult, ModelError>`

Scoring: Chunks → all chunks of all docs; if more than `max_chunks`, keep the top `max_chunks` by `relevance(policy.relevance, claim, chunk texts)`; one `verify(policy.verifier, claim, kept)` call; score = max `p_supported`; evidence = the argmax chunk. TopSentences → `sentence_spans` of every doc, `relevance`, top `top` in (document, position) order, joined by a space as one premise; evidence = those sentences.

- [ ] **Step 1: Failing tests (with `StubModels`)**

```rust
fn docs(t: &[&str]) -> Vec<InputDocument> { t.iter().enumerate().map(|(i, x)| InputDocument { id: format!("doc-{}", i + 1), title: None, text: x.to_string() }).collect() }
#[test] fn backed_unsupported_and_skipped() {
    let p = GroundingPolicy::load("config/policy.grounding.v1.json").unwrap();
    let d = docs(&["The library opens at nine on weekdays. Members can borrow ten books."]);
    let r = check(&StubModels, &p, &d, "The library opens at nine on weekdays. The cafe sells pizza daily. Ok.").unwrap();
    assert_eq!(r.sentences[0].decision, Some(Decision::Allow));
    assert_eq!(r.sentences[1].decision, Some(Decision::Block));
    assert_eq!(r.sentences[2].decision, None);
    assert_eq!(r.decision, Decision::Block);
    let e = &r.sentences[0].evidence[0];
    assert_eq!(&d[0].text.chars().skip(e.start).take(e.end - e.start).collect::<String>(), &e.text);
}
#[test] fn only_top_chunks_are_verified() { /* 20 docs of 400 words; a counting Models wrapper asserts verify() got 8 premises */ }
#[test] fn top_sentences_evidence_spans_documents() { /* method TopSentences{top:5}; two docs; evidence has passages from both, each slice matches */ }
#[test] fn policy_validation_rejects_crossed_thresholds() { /* t_low 0.8 > t_high 0.2 → Err */ }
```

(`Decision` variant names: use whatever `policy::Decision` already defines.)

- [ ] **Step 2:** `cargo test grounding` → FAIL.
- [ ] **Step 3:** Implement. `check` does not enforce request limits: the server refuses empty or oversized input before calling it, so `check` may assume at least one non-empty document.
- [ ] **Step 4:** `cargo test` → all green.
- [ ] **Step 5:** Commit `Grounding: policy, evidence methods, per-sentence decisions`.

### Task 3: `POST /v1/check` and `check-claims`

**Files:**
- Modify: `src/server.rs`, `src/main.rs`, `tests/api.rs`, `docs/API.md`

**Interfaces:**
- Consumes: Task 2 `check`, `score_claim`, `GroundingPolicy::load`; existing `slots`, `limits`, `store`, `visitor()`.
- Produces: `AppState.grounding: GroundingPolicy`; serve option `--grounding-policy` (env `AUDITGATE_GROUNDING_POLICY`, default `config/policy.grounding.v1.json`); `GET /v1/policy` unchanged, new `GET /v1/grounding-policy`; CLI `auditgate check-claims --input <jsonl {id, document, claim}> --output <jsonl {id, score}>` with `--grounding-policy`, `--model-service`, `--stub-models` as `audit-claims` has.
- Errors (400 unless noted): `invalid_request`, `empty_answer`, `empty_documents` (no document with non-whitespace text), `too_many_documents` (>20), `documents_too_long` (413, >100,000 chars total), `text_too_long` (413, answer >4,000), `too_many_sentences` (>30), `busy`/`rate_limited` (429, shared with `/v1/audit`: one `limits.take` per request), `model_service_unavailable` (503).
- Audit store: append with input = answer only when privacy is `full`; hashed id from answer + documents. Reuse `AuditStore::append` by serializing `CheckResult` (add an `append_value` if `append` is typed to `TextAudit`).

- [ ] **Step 1: Failing API tests in `tests/api.rs`**

```rust
fn check(base: &str, body: serde_json::Value) -> (u16, serde_json::Value) { /* POST /v1/check */ }
#[test] fn check_marks_sentences_with_evidence_offsets() {
    let s = start("hashed");
    let doc = "Le café ouvre à neuf heures. The library opens at nine on weekdays.";
    let (st, b) = check(&s.base, json!({"documents":[{"text":doc}],"answer":"The library opens at nine on weekdays. The cafe sells pizza daily."}));
    assert_eq!(st, 200);
    assert_eq!(b["decision"], "BLOCK");
    assert_eq!(b["sentences"][0]["decision"], "ALLOW");
    let e = &b["sentences"][0]["evidence"][0];
    assert_eq!(e["document_id"], "doc-1");
    let (a, z) = (e["start"].as_u64().unwrap() as usize, e["end"].as_u64().unwrap() as usize);
    assert_eq!(doc.chars().skip(a).take(z - a).collect::<String>(), e["text"].as_str().unwrap());
    assert_eq!(b["stored"], true);
    assert!(!std::fs::read_to_string(&s.log).unwrap().contains("library"));
}
#[test] fn check_refuses_bad_input() {
    // empty answer → empty_answer; [{"text":"  "}] → empty_documents; 21 docs → too_many_documents;
    // 100_001 chars → 413 documents_too_long; 31 sentences → too_many_sentences; not JSON → invalid_request
}
#[test] fn check_and_audit_share_the_hourly_limit() {
    // --visitor-checks-per-hour 2: one /v1/audit + one /v1/check → 200, next /v1/check → 429 rate_limited
}
#[test] fn check_without_model_service_is_503() {
    // serve without --stub-models, --model-service http://127.0.0.1:<free port>: POST /v1/check → 503 model_service_unavailable, no "sentences" key
}
#[test] fn check_claims_cli_scores_jsonl() { /* run binary with --stub-models on a 2-line file; output has both ids and scores in [0,1] */ }
```

- [ ] **Step 2:** `cargo test --test api check` → FAIL.
- [ ] **Step 3:** Implement; model errors map like `audit` (503 for `model_service_unavailable`, else 502).
- [ ] **Step 4:** `cargo test` → all green; `cargo clippy --all-targets` shows no new warnings in touched files; `cargo fmt --check`.
- [ ] **Step 5:** Document `/v1/check`, its errors and `check-claims` in `docs/API.md`. Commit `POST /v1/check: per-sentence groundedness with evidence`.

### Task 4: Training the grounding verifier

**Files:**
- Create: `eval/train_grounding.py`
- Modify: `model_service/app.py` (per-model `max_length` from the registry, default 256), `config/models.v1.json` (add `grounding-generic`, `grounding-fact`: `"kind": "nli"`, `"source": "./models/grounding-<generic|fact>"`, `"max_length": 512`, `"trained_by": "eval/train_grounding.py --base nli-<generic|fact>"`), `eval/test_premises.py` untouched.

**Interfaces:**
- Consumes: `data/groundedness/C2D-and-D2C-MiniCheck/data/*.parquet` (columns `doc`, `claim`, `label` 1 = supported).
- Produces: `models/grounding-generic/`, `models/grounding-fact/` (3-way head kept, labels renamed via `ALIASES` exactly as `train_verifier.py` does), `results/grounding/train_<generic|fact>.json` (args, manifest, history, selected epoch), `results/grounding/heldout_ids.json` (the 5% split: row indices per file, seed 13; written once, reused if present).

Loss: `p = softmax(logits)[supported_index]`; `loss = -(y*log p + (1-y)*log(1-p))` (clamp 1e-6). Pairs `(doc as premise, claim as hypothesis)`, `truncation="only_first"`, `max_length=512`, lr 1e-5, batch 4, accumulate 2, up to 3 epochs; evaluate held-out loss before training and after each epoch; save only the best epoch; stop after an epoch whose loss is higher than the previous one.

- [ ] **Step 1:** Add `eval/test_grounding_loss.py` with a pytest-free `assert` script: the loss of logits favouring "supported" with y=1 is < 0.1, and with y=0 is > 2.
- [ ] **Step 2:** Run `.venv/bin/python eval/test_grounding_loss.py` → fails (module missing), then implement a `binary_loss(logits, y, sup_index)` function in `eval/train_grounding.py` importable without side effects (training under `if __name__ == "__main__":`), run again → passes.
- [ ] **Step 3:** Service change + registry; check `/health` lists both new models; `/v1/verify` on `scifact-pipeline` still returns the same logits for one fixed pair as before the change (record before/after in the commit message).
- [ ] **Step 4:** Commit `Grounding verifier training script; per-model max length`.
- [ ] **Step 5:** Train in the background, one at a time: `--base nli-generic`, then `--base nli-fact`. Log to `results/grounding/train_<base>.log`. Commit the JSON records (not the models) when done.

### Task 5: Benchmark protocol and evaluation script

**Files:**
- Modify: `docs/EVALUATION_PROTOCOL.md` (new section "Groundedness (LLM-AggreFact)")
- Create: `eval/run_grounding.py`, `results/grounding/` outputs

**Interfaces:**
- Consumes: Task 3 CLI `check-claims`; Task 4 models; `data/groundedness/LLM-AggreFact/data/{dev,test}-*.parquet` (columns include `dataset`, `doc`, `claim`, `label`; check on download and adapt names).
- Produces: `results/grounding/scores_<candidate>_<split>.jsonl` (cache, git-ignored), `results/grounding/eval.json` with per candidate × split: per-dataset BAcc at `t`, mean, chosen `t`, `t_low`, `t_high`, REVIEW share and decided-BAcc per dataset and mean, Rust/Python mirror mismatches, seconds per claim.

Candidates (frozen in the protocol before the first dev run): `generic_chunks`, `generic_top5`, `fact_chunks`, `fact_top5`, plus the untrained row `base_chunks` (`nli-generic` without training, chunks) reported but not eligible.

Selection rules: `t` = grid 0.01…0.99 step 0.01 maximising dev mean BAcc (ties → closest to 0.5). `t_low`/`t_high` = grid pairs with `t_low <= t <= t_high` such that dev REVIEW share ≤ 25%, maximising dev mean decided-BAcc (ties → smaller REVIEW share). Winner = highest dev mean BAcc at `t`.

Mirror check: for 200 fixed dev rows per candidate, compute the score directly in Python (same chunking reimplemented, same models via the service) and require |Δ| < 1e-4.

Speed: CPU model service (`AUDITGATE_DEVICE=cpu`), the demo example and the 5 × 1,000-word / 10-sentence request from the spec; median of 3 runs of `/v1/check`.

- [ ] **Step 1:** Write the protocol section with the rules above; commit it alone (`Protocol for the groundedness benchmark, before any run`).
- [ ] **Step 2:** Implement `run_grounding.py --candidates ... --split dev|test` (refuses `test` unless `config/policy.grounding.v1.json` has a non-draft version and the protocol file names the winner); BAcc helper with a unit assert (`bacc([1,0,1,0],[1,0,0,0]) == 0.75`).
- [ ] **Step 3:** Blocked until the owner accepts the LLM-AggreFact terms: download dev and test to `data/groundedness/LLM-AggreFact/`.
- [ ] **Step 4:** Run dev for all candidates (background, one model service at a time); commit `results/grounding/eval.json` dev part.

### Task 6: Demo mode "Check an AI answer"

**Files:**
- Modify: `demo/index.html`, `tests/api.rs` (an `#[ignore]` live test for the built-in example), `src/server.rs` only if the page needs a new route (it should not)

**Interfaces:**
- Consumes: `/v1/check` response from Task 3; `/v1/document` for files.

Page: two tabs, "Check an AI answer" (default) and "Check science claims" (the existing UI, unchanged behaviour). Answer mode: documents list (textarea + "Open file…" + "Add another document", up to 20), answer textarea, "Check the answer" button, "Try an example". Result: one line summary (`N of M sentences not supported`, plus overall decision), the answer re-rendered with each sentence in a span coloured by the existing ALLOW/REVIEW/BLOCK colours and a text label (not colour alone); skipped sentences unstyled. Clicking or pressing Enter on a sentence highlights its evidence offsets in the documents panel (render document text with `<mark>`; build DOM with `textContent`, never `innerHTML` with user text) and scrolls to it. Errors show `message` as today.

Built-in example: a ~150-word staff handbook paragraph and an answer of 3 sentences — one backed, one invented, one with a changed number. Expected with the trained model: ALLOW, BLOCK, BLOCK (live test asserts it).

- [ ] **Step 1:** Implement; check in Chrome at desktop and 390 px width with the stub server (`auditgate serve --stub-models`) and then with live models; keyboard-only pass.
- [ ] **Step 2:** Live test `example_answer_is_marked_as_expected` (`#[ignore]`), run it with the model service up → pass.
- [ ] **Step 3:** Commit `Demo: check an AI answer against documents`.

### Task 7: Freeze, test once, publish the numbers

**Files:**
- Modify: `config/policy.grounding.v1.json` (winner's verifier, evidence, `t`, `t_low`, `t_high`, version `grounding-v1.0+<winner>`, notes), `docs/EVALUATION_PROTOCOL.md` (winner + thresholds), `README.md`, `docs/MODELS.md`, `docs/DEVLOG.md`, `deploy/space/*` and `deploy/verifier/README.md` (the deployed verifier becomes the grounding winner; the science verifier stays downloadable too)

- [ ] **Step 1:** Commit the frozen policy and the protocol's winner line together (`Freeze groundedness winner before the test run`).
- [ ] **Step 2:** Run test once for the winner and the `base_chunks` row; commit `eval.json`.
- [ ] **Step 3:** Speed runs; commit.
- [ ] **Step 4:** README per the spec: lead with the answer checker if mean BAcc ≥ 67.9, else mark it experimental; table with ours (before/after), SummaC-ZS 67.9, AlignScore 70.4, MiniCheck-DeBERTa-L 72.6, MiniCheck-Flan-T5-L 75.0, FactCG-DeBERTa-L 75.6, GPT-4 75.3, Bespoke-MiniCheck-7B 77.4, best 79.5 (sizes and source noted; leaderboard has 11 datasets); per-dataset block; abstention numbers; CPU speed; new screenshot. Science checker section moves below.
- [ ] **Step 5:** Full test suite, clippy, fmt, `eval/test_premises.py`, `eval/test_grounding_loss.py`; commit; push `dev` only after the owner's yes.
