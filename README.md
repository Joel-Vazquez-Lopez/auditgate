# AuditGate

AuditGate checks the claims in a text against evidence and decides what may happen to it: **ALLOW**, **REVIEW** or
**BLOCK**. When the evidence doesn't settle a claim, it says so and leaves the call to a person.

![The demo page: a text with three claims, one supported, one contradicted and one left for review](docs/images/demo.jpg)

A Rust service does the retrieval, the decision and the record keeping. A small Python service runs the models
locally. Every decision comes with the sentences behind it, the model versions and the policy that was applied.

## How it works

```mermaid
flowchart LR
    T[Text or document] --> C[Split into claims]
    C --> R[Find documents<br/>BM25]
    R --> S[Pick the closest<br/>sentences]
    S --> V[Verify each document<br/>fine-tuned DeBERTa]
    V --> P{Policy}
    P -->|support is strong| A[ALLOW]
    P -->|contradiction is strong| B[BLOCK]
    P -->|neither, or both| W[REVIEW]
```

Missing evidence is never treated as contradiction: a claim with no evidence can only end in REVIEW.

## Results

The protocol, the splits and the selection rules were written down [before the held-out runs](docs/EVALUATION_PROTOCOL.md).
Every number below comes from the complete Rust pipeline, searching the whole document collection.

| | SciFact (300 scientific claims) | | Climate-FEVER (1,535 claims, not used in training) | |
|---|---:|---:|---:|---:|
| | **Version 1** | **Version 2** | **Version 1** | **Version 2** |
| Right decision, REVIEW included | 54.7% | **70.0%** | 45.1% | **48.3%** |
| Sent to review | 70.0% | **50.7%** | 76.9% | **71.7%** |
| Wrongly allowed, share of all claims | 3.0% | 4.3% | 2.8% | 4.6% |
| Wrongly blocked, share of all claims | 4.7% | 5.3% | 8.7% | 8.2% |
| Wrong when it does decide | 25.6% | 19.6% | 49.7% | 45.2% |

The first two rows improved on both sets, and the rise in wrongly allowed claims on Climate-FEVER is also real: their 95% intervals for
the difference exclude zero (`eval/compare.py`). The change in wrong decisions on SciFact could be chance.

**What changed in version 2.** Version 1's verifier was trained on hand-picked evidence, but in use it sees whatever the
search returns. Version 2 was trained on evidence that looks like the real thing, including documents that are on topic
but don't settle the claim.

### Read these before trusting it

- **It is for assisting a reviewer, not replacing one.** On SciFact, about 1 in 5 automatic decisions is wrong.
- **It doesn't transfer well.** Outside biomedical text, almost half of its automatic decisions are wrong.
- **The 5% error targets are not guaranteed.** They were met on the calibration data, but wrong blocks exceed 5% on both
  held-out sets.
- **It can decide without the right document.** With the annotated evidence removed, version 2 still decides 27% of those
  SciFact claims (version 1: 13%). Some remaining documents may be valid evidence that nobody annotated.
- **Version 2 is a second look.** Version 1's held-out results were known when it was designed. Its rules were fixed in
  advance and only the winner was run, but its numbers are weaker evidence than a first look.
- Opinions and questions are checked as if they were facts, and usually end in REVIEW. English only.

## Run it

The trained verifier isn't in the repository. [docs/MODELS.md](docs/MODELS.md) explains how to rebuild it and the data
(about 40 minutes of training on an Apple M2).

**With Docker:**

```sh
docker compose up --build      # then open http://localhost:3000
```

**Without Docker:**

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn model_service.app:app --port 8001 &
cargo run --release -- serve --corpus data/eval/scifact_corpus.jsonl     # http://localhost:3000
```

**Just to see the page**, with no models and no real checking: `cargo run -- serve --stub-models`

To use your own documents, pass a JSONL file with one document per line:
`{"document_id": "…", "title": "…", "passages": [{"text": "one sentence"}]}`. Expect accuracy closer to the
Climate-FEVER column unless they are biomedical abstracts.

The API has no authentication, so it only listens on your own machine by default. Put a proxy with authentication in front before
exposing it.

## Searching the web (experimental)

Set `TAVILY_API_KEY` (for Docker, in a git-ignored `.env` file) and the demo can look for evidence on the web instead of in
the collection. Each claim is then **sent to Tavily**, a paid search service. Pages change and can be wrong, and the
accuracy of this mode hasn't been measured. It has been tested with a simulated search service only.

## API

`POST /v1/audit {"text": "…"}` returns the decision, every claim and its evidence. `POST /v1/document` extracts the text
of a TXT, Markdown, PDF or Word file. Records keep hashes instead of the submitted text unless you choose otherwise.
Full reference: [docs/API.md](docs/API.md).

## Repository

| Path | Contents |
|---|---|
| `src/` | Rust service: `pipeline.rs`, `policy.rs` (decision rule), `server.rs`, `web.rs` |
| `model_service/` | Python service that runs the models |
| `config/` | Policies and pinned model versions |
| `demo/` | The demo page |
| `eval/`, `results/v1/` | Training, evaluation and recorded results, including what didn't work |
| `src/legacy.rs`, `src/tacer/`, `frontend/` | The earlier web pipeline and its Streamlit page, no longer maintained |

Tests: `cargo test` needs no models. `cargo test -- --ignored` needs the model service; one of those tests also needs a
classifier that is no longer available.

Not built: detection of personal data, prompt injection or toxicity; authentication; metrics; Kubernetes.

## License

MIT. The models and datasets have their own licences: [docs/MODELS.md](docs/MODELS.md).
