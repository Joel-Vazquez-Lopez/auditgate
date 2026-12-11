# AuditGate

**Evidence-grounded decision engine for responsible NLP systems.**

AuditGate is a Rust-based service for auditing text before it is shown to a user, stored, or passed downstream to another AI system. Instead of acting as a generic moderation or guardrail API, AuditGate focuses on a harder question:

> **When does an AI system have enough evidence and confidence to act automatically, and when should it abstain?**

Given an input text, AuditGate decomposes it into factual claims, retrieves supporting evidence, verifies each claim, evaluates additional safety and privacy signals, and combines those uncertain signals through a versioned policy engine.

The final output is one of three decisions:

* **ALLOW** — sufficiently supported and low risk
* **REVIEW** — uncertain, weakly supported, conflicting, or policy-sensitive
* **BLOCK** — strongly contradicted or subject to a high-severity policy rule

Every decision is designed to be **auditable**: the API returns evidence snippets, confidence values, model versions, policy metadata, decision reasons, latency information, and a persistent audit ID.

> **Read this first.** Most of this README describes the *target* design. Section [V0.1: what actually runs](#v01-what-actually-runs) lists what is implemented and verified today; everything else (risk detectors, calibration, audit store, observability, Kubernetes, MLOps) is planned, not built.

---

## V0.1: what actually runs

One reproducible, offline workflow:

```text
input text
  → sentence split + T5 claim extraction (Babelscape/t5-base-summarization-claim-extractor), with an NLI faithfulness gate
  → BM25 retrieval over a local JSONL corpus (best passage per document, top 3)
  → relevance gate: a passage must contain ≥ 50% of the claim's content words
  → NLI verification per passage (cross-encoder/nli-deberta-v3-base)
  → policy: ALLOW if any passage supports with confidence ≥ 0.90 and none contradicts with ≥ 0.90;
            BLOCK if one contradicts with ≥ 0.90 and none supports; otherwise REVIEW
  → JSON: overall decision + per-claim decision, reason, source sentence (source_id, paragraph),
          and evidence (document id, title, passage, BM25 score, NLI label and confidence)
```

### Implemented vs planned

| Component | Status |
|---|---|
| Claim extraction (T5) + faithfulness gate + exact-source fallback | ✅ implemented (model service `/extract`, `/faithfulness`) |
| Verifiability classifier (DistilBERT) | ⚠️ code implemented; the trained weights are **not in the repository**. Without `verifiability/models/distilbert/best`, every claim is treated as verifiable. |
| BM25 retrieval over a local corpus (`--corpus`) | ✅ implemented, used by V0.1 |
| Web retrieval (Tavily) + TACER adaptive acquisition | ✅ implemented, **not** part of V0.1 (needs an API key and live web; not reproducible) |
| NLI verification + three-way policy | ✅ implemented |
| HTTP API (`serve`), document upload, Streamlit frontend | implemented earlier; not re-verified for V0.1 |
| Risk detectors (PII, prompt injection, toxicity), calibration, versioned policies, audit store, metrics, Docker/Kubernetes, CI | ❌ planned |

### Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt sentencepiece protobuf
.venv/bin/uvicorn model_service.app:app --host 127.0.0.1 --port 8001   # first start downloads the models
cargo build --release
./target/release/auditgate --corpus examples/corpus.jsonl "Uppsala University is the oldest university in Sweden."
.venv/bin/python scripts/check_v0_1.py    # the three reference cases below
cargo test --release                      # 14 tests; 1 ignored (needs the trained verifiability model)
```

Corpus format, one JSON object per line: `{"document_id": "...", "title": "...", "passages": [{"text": "..."}]}`.

### Measured results (V0.1 reference cases)

Measured on 11 Dec 2026 on an Apple M2 (PyTorch 2.15 on MPS, Rust 1.98), with the 4-document fixture corpus `examples/corpus.jsonl`. Full outputs: `results/v0_1/cases.json`.

| Case | Input | Expected | Got | Deciding evidence | Wall time |
|---|---|---|---|---|---:|
| Supported | Uppsala University is the oldest university in Sweden. | ALLOW | **ALLOW** | `uppsala-university`: supported, 0.995 | 3.8 s |
| Contradicted | At sea level, pure water boils at 50 degrees Celsius. | BLOCK | **BLOCK** | `boiling-point-of-water`: contradicted, 1.000 | 2.4 s |
| Insufficient evidence | The Great Wall of China is visible from the Moon with the naked eye. | REVIEW | **REVIEW** | no passage passed the relevance gate | 0.8 s |

These are three smoke tests on a hand-written corpus, **not a benchmark**. Wall time includes process start-up and model-service calls, with models already loaded.

Finding from this run: without the relevance gate, the first run gave 1/3. BM25 also returned passages that share only common words, and the NLI model labelled those unrelated passages "contradicted" with confidence ≥ 0.999. That turned the supported case into REVIEW (conflicting signals) and the no-evidence case into BLOCK. The gate fixed both.

Earlier recorded verifier results (SciFact dev, gold evidence; see `results/verifier_results.md`): the generic NLI model used at runtime scored 0.415 accuracy, a SciFact fine-tuned verifier 0.872. The fine-tuned verifier is not wired into the runtime.

### Known limitations and what remains

- Verifiability: train and ship (or publish) the DistilBERT classifier; until then opinions and questions are checked like facts.
- Relevance gate is lexical: paraphrased evidence with different words is dropped (it then goes to REVIEW, never ALLOW/BLOCK).
- Verifier: the runtime NLI model is generic and weak on scientific claims (0.415 above); swapping in the fine-tuned SciFact verifier is the next accuracy step.
- Thresholds (0.90 confidence, 0.50 coverage) are fixed, not calibrated.
- Evaluation: run the workflow on a labelled set (e.g. SciFact with its corpus) and report false-allow / false-block / review rates.

---

## Why AuditGate?

Production NLP systems rarely fail because a single classifier is completely unusable. More often, failures arise because downstream systems treat uncertain model outputs as if they were certain.

AuditGate treats uncertainty as a first-class engineering problem.

The project explores whether factual evidence, model confidence, detector uncertainty, and policy constraints can be combined into a decision layer that knows when **not** to automate.

### Core question

> **How can an NLP system combine imperfect evidence, calibrated model confidence, and heterogeneous risk signals to make auditable allow/review/block decisions while learning when to abstain?**

---

## System Overview

```mermaid
flowchart TD
    A[Client / AI Application] --> B[AuditGate Rust API]
    B --> C[Claim Extraction]
    C --> D[Evidence Retrieval]
    D --> E[Claim Verification]

    B --> F[Risk Detectors]
    F --> F1[PII]
    F --> F2[Prompt Injection]
    F --> F3[Toxicity / Unsafe Language]

    E --> G[Confidence & Evidence Scoring]
    F1 --> G
    F2 --> G
    F3 --> G

    G --> H[Versioned Policy Engine]
    H --> I[ALLOW]
    H --> J[REVIEW]
    H --> K[BLOCK]

    H --> L[(Audit Store)]
    B --> M[Metrics / Traces / Logs]
```

### Decision Pipeline

```text
text
  ↓
claim decomposition
  ↓
evidence retrieval
  ↓
claim verification
  ↓
risk detection
  ↓
confidence calibration
  ↓
versioned policy engine
  ↓
ALLOW | REVIEW | BLOCK
```

A key design principle is:

> **Insufficient evidence is not the same as contradiction.**

If AuditGate cannot establish whether a claim is true or false with sufficient confidence, the preferred outcome is **REVIEW**, not an unjustified automatic decision.

---

## Architecture

AuditGate is intentionally designed as a small number of well-defined production components rather than a collection of unnecessary microservices.

```text
┌──────────────────────────────┐
│        Client / AI App       │
└──────────────┬───────────────┘
               │
          POST /v1/audit
               │
               ▼
┌──────────────────────────────┐
│        AuditGate API         │
│      Rust + Axum + Tokio     │
│                              │
│  Claim extraction            │
│  Evidence retrieval          │
│  Verification                │
│  Risk detectors              │
│  Calibration                 │
│  Policy engine               │
└──────────────┬───────────────┘
               │
      ┌────────┼─────────┐
      ▼        ▼         ▼
 PostgreSQL  Metrics   Traces / Logs
             │
         Prometheus
```

ML components will be exposed behind internal interfaces so that inference backends can be changed without modifying the decision engine.

---

## Initial Scope

The first implementation focuses on a complete vertical slice rather than broad feature coverage.

### MVP

* Rust HTTP API using **Axum** and **Tokio**
* Claim decomposition for short factual passages
* Retrieval from a controlled local knowledge base
* Claim verification with `supported`, `contradicted`, and `insufficient_evidence` outputs
* Initial PII and prompt-injection detectors
* Confidence-aware **ALLOW / REVIEW / BLOCK** policy engine
* Structured JSON responses with evidence provenance
* Persistent audit IDs and model/policy metadata
* Structured logging and metrics
* Docker containerisation
* Kubernetes deployment with readiness/liveness probes
* Reproducible evaluation pipeline

### Stretch Goals

* Hybrid sparse + dense retrieval
* Evidence reranking
* Four-way verification with `partially_supported`
* Probability calibration
* Selective prediction / abstention optimisation
* Conflicting-evidence handling
* Human-review feedback loop
* ONNX inference from Rust
* Policy hot-reloading and versioning
* Drift monitoring
* Grafana dashboards
* Canary model deployment
* Live trusted-source retrieval

---

## API

### Audit Text

```http
POST /v1/audit
```

Example request:

```json
{
  "text": "The Eiffel Tower is located in Berlin and was completed in 1889.",
  "context": {
    "application": "assistant-demo",
    "user_id": "anonymous"
  },
  "policy_id": "default"
}
```

Example response:

```json
{
  "audit_id": "agt_01JAB8WK74Q2PXF3",
  "decision": "block",
  "decision_confidence": 0.94,
  "claims": [
    {
      "claim_id": "claim_001",
      "text": "The Eiffel Tower is located in Berlin.",
      "verification": "contradicted",
      "confidence": 0.98,
      "evidence": [
        {
          "document_id": "kb_00491",
          "snippet": "The Eiffel Tower is located on the Champ de Mars in Paris, France.",
          "retrieval_score": 0.91,
          "source_trust": 0.97
        }
      ]
    },
    {
      "claim_id": "claim_002",
      "text": "The Eiffel Tower was completed in 1889.",
      "verification": "supported",
      "confidence": 0.96
    }
  ],
  "risks": {
    "pii": {
      "detected": false,
      "score": 0.01
    },
    "prompt_injection": {
      "detected": false,
      "score": 0.01
    }
  },
  "policy": {
    "id": "default",
    "version": "1.0.0"
  },
  "models": {
    "retriever": "auditgate-retriever@0.1.0",
    "verifier": "auditgate-verifier@0.1.0"
  }
}
```

Additional planned endpoints:

```text
POST /v1/audit/batch
GET  /v1/audits/{audit_id}
GET  /v1/models
GET  /v1/policies
GET  /health/live
GET  /health/ready
GET  /metrics
```

---

## Evaluation Strategy

AuditGate will be evaluated as a **pipeline**, not simply as a single classifier.

### Evidence Retrieval

Planned metrics:

* Recall@k
* MRR
* nDCG@k

### Claim Verification

Planned metrics:

* Macro F1
* Per-class precision and recall
* Confusion matrix
* Negative log-likelihood
* Brier score
* Expected Calibration Error

### Selective Prediction and Abstention

A central experiment will evaluate whether AuditGate can improve reliability by routing uncertain examples to human review.

For a confidence threshold `τ`:

```text
confidence < τ  →  REVIEW
confidence ≥ τ  →  automated decision
```

The primary analysis will measure:

* **Coverage** — fraction of examples automatically decided
* **Selective risk** — error rate among non-abstained predictions
* **Risk–coverage curve**
* **Area Under the Risk–Coverage Curve (AURC)**
* False-allow rate
* Review rate

The project will compare strategies such as:

```text
random abstention
vs
raw model confidence
vs
calibrated confidence
vs
evidence-aware confidence
```

This allows the system to optimise not only prediction accuracy, but the more operationally relevant question:

> **Which predictions should be trusted enough to automate?**

---

## Failure Analysis

End-to-end errors will be decomposed by pipeline stage:

```text
claim extraction failure
retrieval failure
verification failure
calibration failure
detector failure
policy failure
```

This allows model failures to be distinguished from upstream evidence failures and downstream decision-policy failures.

---

## Technology Stack

### Systems

* Rust
* Axum
* Tokio
* Tower / tower-http
* Serde
* SQLx

### ML / NLP

* BM25 / lexical retrieval for the initial baseline
* Dense retrieval as a later extension
* NLI-based factual claim verification
* ONNX Runtime or external inference worker where appropriate

### Storage

* PostgreSQL
* Optional Qdrant vector store for dense retrieval

### Observability

* `tracing`
* OpenTelemetry
* Prometheus
* Grafana

### Infrastructure

* Docker
* Docker Compose
* Kubernetes
* Horizontal Pod Autoscaler
* GitHub Actions

---

## MLOps

AuditGate treats model behaviour as part of the deployable software contract.

Planned CI checks include:

```text
cargo fmt --check
cargo clippy
cargo test
integration tests
model evaluation regression tests
Docker image build
security scanning
```

Later evaluation gates may enforce constraints such as:

```text
minimum verification macro-F1
maximum calibration error
maximum false-allow rate
maximum P95 latency
```

Every production decision should be attributable to the exact model and policy versions that generated it.

---

## Kubernetes Deployment

The first Kubernetes deployment will include:

* `Deployment`
* `Service`
* `ConfigMap`
* `Secret`
* Readiness probe
* Liveness probe
* Resource requests and limits
* `HorizontalPodAutoscaler`

Load testing will report throughput and latency statistics including P50, P95, P99, request failure rate, and scaling behaviour under increasing concurrency.

---

## Repository Structure

Planned layout:

```text
.
├── src/
│   ├── api/
│   ├── claims/
│   ├── retrieval/
│   ├── verification/
│   ├── detectors/
│   ├── policy/
│   ├── audit/
│   ├── telemetry/
│   └── main.rs
├── tests/
├── data/
│   ├── corpus/
│   └── evaluation/
├── experiments/
├── policies/
├── deploy/
│   └── kubernetes/
├── dashboards/
├── Dockerfile
├── docker-compose.yml
├── Cargo.toml
└── README.md
```

The structure will evolve as implementation begins.

---

## Roadmap

### Phase 1 — Vertical Slice

```text
input → claims → evidence → verification → decision → JSON
```

### Phase 2 — Evaluation & Uncertainty

Calibration, abstention, risk–coverage evaluation, detector integration, and policy versioning.

### Phase 3 — Productionisation

Persistence, observability, Docker, Kubernetes, CI/CD, and load testing.

### Phase 4 — Research Extensions

Hybrid retrieval, evidence disagreement, reviewer feedback, model deployment experiments, and advanced selective prediction.

---

## Responsible AI Principles

AuditGate is designed around five principles:

1. **Evidence over unsupported confidence** — decisions should expose the evidence that justified them.
2. **Abstention over unjustified certainty** — uncertain cases should be routed for review rather than forced into an automatic decision.
3. **Traceability** — outputs should identify the models, policies, evidence, and thresholds involved.
4. **Separation of uncertainty from falsity** — inability to verify a claim is not evidence that the claim is false.
5. **Measurable safety trade-offs** — review rate, coverage, false allows, false blocks, and calibration should be quantified rather than hidden behind a single accuracy metric.

---

## Status

**V0.1 release candidate:** one offline, reproducible workflow (see [V0.1: what actually runs](#v01-what-actually-runs)). The sections above that describe detectors, calibration, storage, observability, MLOps and Kubernetes are the target design, not current functionality. Only results reproduced from the implemented system are reported.

---

## License

MIT
