# AuditGate HTTP API (v1)

Status: **implemented and tested** (`tests/api.rs` drives every endpoint below through the real binary).

```sh
.venv/bin/uvicorn model_service.app:app --host 127.0.0.1 --port 8001 &   # models (local, no paid APIs)
cargo run --release -- serve --corpus examples/corpus.jsonl --policy config/policy.v2.json
# without models (deterministic lexical stub; NOT verification): add --stub-models
```

The server binds to `127.0.0.1:3000` by default (`--addr`, `AUDITGATE_ADDR`). It has no authentication:
expose it beyond loopback only behind a proxy that adds it.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Demo page (uses the same API) |
| GET | `/health` | `200 {status, policy_version, model_service, audit_store}`; `503` if the model service is unreachable |
| GET | `/v1/policy` | The active policy, exactly as loaded (thresholds, temperature, models) |
| GET | `/v1/corpus` | The evidence in use: `{name, documents, web_search}` (`web_search`: is web mode available?) |
| POST | `/v1/audit` | Audit a text: body `{"text": "...", "source": "corpus"}` (≤ 4000 characters; `source` is `corpus`, the default, or `web`) |
| POST | `/v1/document` | Text of an uploaded TXT, Markdown, PDF or Word file (multipart field `file`, ≤ 10 MB): `{text, characters, truncated}`. `text` holds the first 4000 characters, or 100,000 with `?purpose=evidence` (a document to check an answer against). Nothing is audited or stored |
| POST | `/v1/check` | Is an AI answer backed by the documents it was given? Body `{"documents": [{"text": "...", "id": "optional", "title": "optional"}], "answer": "..."}`. See below |
| GET | `/v1/grounding-policy` | The policy of `/v1/check`, exactly as loaded |
| GET | `/v1/audits/{id}` | A stored audit or check record (`404` if absent or storage is off) |

## `POST /v1/audit` response

```jsonc
{
  "id": "ag_…",                 // audit record id
  "created_at": "2026-…Z",
  "stored": true,               // false with --no-audit-log
  "source": "corpus | web",
  "decision": "ALLOW | REVIEW | BLOCK | NO_CHECK_NEEDED",   // most severe claim decision
  "reason": "…",                // one-sentence summary
  "policy_version": "policy-v1.0…",
  "models": [{"name": "…", "revision": "…"}],              // exact models used
  "claims": [{
    "claim": "…", "source_index": 0, "source_text": "…",  // where the claim came from
    "verifiable": true,
    "status": "supported | contradicted | conflicting | insufficient_evidence | non_verifiable",
    "decision": "ALLOW | REVIEW | BLOCK | NO_CHECK_NEEDED",
    "reason": "…",              // why, including why the system abstained
    "confidence": 0.98, "max_support": 0.98, "max_contradiction": 0.01,   // calibrated probabilities
    "documents_retrieved": 5, "sentences_scored": 40,
    "evidence": [{              // one premise per document that passed the relevance gate
      "document_id": "…", "title": "…", "rank": 1, "bm25_score": 11.2,
      "sentences": [{"index": 0, "text": "…", "relevance": 0.75}],
      "label": "supported", "probabilities": {"supported": …, "contradicted": …, "insufficient_evidence": …},
      "logits": [s, c, n]       // raw verifier output; null where the model has no such class
    }],
    "rejected": [{…}]           // best sentences that failed the relevance gate (explains abstentions)
  }],
  "timings": {"extraction_ms": …, "retrieval_ms": …, "relevance_ms": …, "verification_ms": …, "total_ms": …}
}
```

### Decision rule (`src/policy.rs::decide`)

Per claim, with calibrated probabilities over the evidence that passed the relevance gate:

1. not verifiable → `NO_CHECK_NEEDED`
2. no relevant evidence → `insufficient_evidence` → `REVIEW`
3. support ≥ τs **and** contradiction ≥ τc on different evidence → `conflicting` → `REVIEW`
4. support ≥ τs → `ALLOW`; contradiction ≥ τc → `BLOCK`
5. otherwise → `insufficient_evidence` → `REVIEW`

Insufficient evidence can only lead to `REVIEW`, never to `BLOCK`. The text-level decision is the most
severe claim decision (`NO_CHECK_NEEDED < ALLOW < REVIEW < BLOCK`).

## Web evidence (experimental)

Off unless the server is started with `TAVILY_API_KEY` set. With `"source": "web"`, each claim is **sent to Tavily**
(one advanced search, 2 credits at the time of writing) and the returned excerpts replace the corpus documents; the same policy decides.
The server never opens the result pages itself. `document_id` is the page address and `bm25_score` is the search
service's score. At most 10 claims per text. The same text can give another decision later, and this mode's
accuracy has not been measured. With `--privacy hashed`, page addresses are stored as hashes.

## `POST /v1/check`

Checks each sentence of `answer` against the documents. Limits: 1–20 documents, at most 100,000 characters
together, an answer of at most 4,000 characters and 30 sentences. Documents without an `id` get `doc-1`, `doc-2`, … by
position.

```json
{
  "id": "...", "created_at": "...", "stored": true,
  "decision": "BLOCK",
  "sentences": [
    { "index": 0, "text": "...", "start": 0, "end": 38, "decision": "ALLOW", "score": 0.97,
      "evidence": [ { "document_id": "doc-1", "text": "...", "start": 29, "end": 67 } ] },
    { "index": 1, "text": "...", "start": 39, "end": 66, "decision": "BLOCK", "score": 0.01, "evidence": [ ... ] }
  ],
  "policy_version": "grounding-v1.0+...", "model": { "name": "...", "revision": "..." },
  "timings": { "total_ms": 412, "verify_ms": 398 }
}
```

- `score` is the probability that the documents support the sentence. At or above the policy's `t_high`: `ALLOW`;
  at or below `t_low`: `BLOCK` ("not supported by the documents": contradicted or simply not there); between:
  `REVIEW`. Sentences of fewer than 3 words are `"skipped"` (no score, no evidence).
- `decision` for the whole answer: `BLOCK` if any sentence is, else `REVIEW` if any is, else `ALLOW`; `NO_CHECK_NEEDED`
  when every sentence was skipped ("Yes. Sure."). An answer of 20 or more non-space characters in which no sentence
  has 3 words (text without spaces between words, such as Chinese or Japanese) is refused with 422 `unsupported_text`.
- `start`/`end` count characters (Unicode scalar values, not bytes) in the answer exactly as sent (leading blank
  lines included), and for `evidence` in that document's `text`.
- `evidence` is the passage the score came from: one chunk of whole sentences (policy `"method": "chunks"`), or
  the most relevant sentences of all documents (`"top_sentences"`).
- Shares the concurrency slots and the hourly limits with `/v1/audit`; one check counts once. Stored like audits:
  in `hashed` mode, hashes and positions only, no text.

For evaluation, `auditgate check-claims --input pairs.jsonl --output scores.jsonl` scores lines
`{"id", "document", "claim"}` and writes `{"id", "score", "evidence"}`, with the same `--grounding-policy`,
`--model-service` and `--stub-models` options as the server.

## Errors

Every error is JSON `{"error": "<code>", "message": "…"}`.

| Status | Code | When |
|---|---|---|
| 400 | `invalid_request`, `empty_text` | malformed body, blank text |
| 400 | `web_search_disabled`, `too_many_claims` | no search key on this server; more than 10 claims in a web audit |
| 400 | `empty_answer`, `empty_documents`, `too_many_documents`, `too_many_sentences` | `/v1/check`: blank answer; no document with text; more than 20 documents; more than 30 sentences |
| 400 | `invalid_upload` | `/v1/document` without a `file` form field |
| 413 | `text_too_long`, `file_too_large`, `documents_too_long` | more than 4000 characters (text or answer); a document over 10 MB; `/v1/check` documents over 100,000 characters together |
| 422 | `unreadable_document` | unsupported, damaged, empty or scanned document |
| 422 | `unsupported_text` | `/v1/check`: no sentence of the answer could be checked (see above) |
| 429 | `busy` | `--max-concurrent` audits (default 4, `AUDITGATE_MAX_CONCURRENT`) are already running |
| 429 | `rate_limited` | an hourly limit is reached: `--visitor-checks-per-hour` or `--total-checks-per-hour` (both off by default; `AUDITGATE_VISITOR_CHECKS_PER_HOUR`, `AUDITGATE_TOTAL_CHECKS_PER_HOUR`). `Retry-After` gives the seconds left. Visitors are told apart by address; with `--behind-proxy` (`AUDITGATE_BEHIND_PROXY`) by the first `X-Forwarded-For` address, which a client can forge, so set a total limit too. Counts are kept in memory only |
| 502 | `extraction_failed` | claims could not be extracted, including when the model service is down during extraction |
| 502 | `model_service_error`, `model_service_bad_response` | the model service failed or answered unexpectedly |
| 502 | `web_search_failed` | the search service failed, refused the key or reached its limit |
| 503 | `model_service_unavailable` | the model service is not reachable |
| 404 | `not_found`, `audit_store_disabled` | unknown audit id; storage is off |
| 500 | `internal_error`, `audit_store_error` | unexpected pipeline error; the audit log could not be read |

If writing the record fails, the audit is still returned with `"stored": false` and an `audit_store_failed`
event is logged.

## Audit records and privacy

Records are appended to a JSONL file (`--audit-log`, default `audit/audit_log.jsonl`; `--no-audit-log` to
disable). `--privacy hashed` (default) stores SHA-256 hashes of the input and of each claim, decisions,
scores, model versions and evidence *references* (document id, sentence indices): never the submitted text.
`--privacy full` also stores the texts. Records are not deleted automatically.

## Logs

One JSON object per line on stderr (`ts`, `level`, `event`, fields), e.g. `engine_ready`, `audit`
(id, decision, claim count, total time), `audit_failed`, `audit_store_failed`. Submitted text is never logged.

## Model service (internal)

The Rust core calls `POST /v1/relevance {model, claim, passages}` → `{scores, model}` and
`POST /v1/verify {model, claim, premises}` → `{logits, model}` (class order
`supported, contradicted, insufficient_evidence`). Models and pinned revisions: `config/models.v1.json`.
