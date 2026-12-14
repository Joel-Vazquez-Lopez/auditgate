# AuditGate

AuditGate checks whether an AI assistant's answer is backed by the documents it was given. Each sentence of the answer
is marked **backed**, **not supported** or **unsure, a person should look**, and every mark shows the passage it was
checked against. It runs on your own machine: no API calls, and the documents never leave it.

**[Try it in your browser](https://colab.research.google.com/github/Joel-Vazquez-Lopez/auditgate/blob/main/notebooks/try_auditgate.ipynb)**: a free Colab notebook with the published model; paste your own documents and
answer, press run. No install.

![The demo checking an AI answer against a staff handbook: two sentences backed, one not supported, each with the passage it was checked against](docs/images/answer-check.gif)

A Rust service splits the answer, picks the evidence, applies the decision policy and keeps the records. A small Python
service runs the models locally. A second mode checks scientific claims against a collection of research abstracts
([below](#checking-scientific-claims)).

## Results

On [LLM-AggreFact](https://llm-aggrefact.github.io/), a public benchmark of 11 datasets of claims written about
documents (news summaries, dialogue summaries, answers from AI systems), each labelled supported or not:

| Checker | Size | Mean balanced accuracy, 11 datasets |
|---|---:|---:|
| SummaC-ZS | 0.1B | 67.7 |
| AlignScore | 0.4B | 70.5 |
| **AuditGate** (`grounding-v1.0+fact_chunks`) | **0.2B** | **71.9** |
| MiniCheck-DeBERTa-L | 0.4B | 73.1 |
| MiniCheck-RoBERTa-L | 0.4B | 73.5 |
| MiniCheck-Flan-T5-L | 0.8B | 75.0 |
| FactCG-DeBERTa-L | 0.4B | 75.6 |
| gpt-4o (2024-05-13) | – | 75.9 |
| Bespoke-MiniCheck-7B | 7B | 77.4 |
| Best listed on 2026-12-14 | – | 79.5 |
| *An off-the-shelf NLI model, untrained here* (`cross-encoder/nli-deberta-v3-base`) | *0.2B* | *62.4* |

Other rows: the leaderboard on 2026-12-14, averaged over its 11 per-dataset scores
([snapshot](results/grounding/leaderboard_2026-12-14.json)). Their thresholds were chosen by their authors.

**In short:** above AlignScore and 1.2 points below MiniCheck's DeBERTa-large model, with a model less than half its size,
trained on MiniCheck's public training data (14,395 pairs, MIT) in about three hours on a laptop. An off-the-shelf NLI
model of the same size, used as it comes, scores 9.5 points lower. (The starting point of AuditGate's model,
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, was not scored on its own.)

**How it was measured.** The rules were [written down before any run](docs/EVALUATION_PROTOCOL.md): four candidate
configurations, chosen between on the benchmark's `dev` split, then the winner frozen and committed before the `test`
split was scored once, in full (29,320 claims). Every score comes from the Rust pipeline that serves the API, and 200
`dev` rows per candidate were re-scored in Python to check it (largest difference below 1e-15). One change was made during the run and is
recorded in the protocol: on this laptop, full `dev` took about 4 hours per candidate, so the choice was made on a fixed
sample of up to 600 rows per dataset (6,208 rows), before any score was read. The winner scored 71.5 on that sample and
71.9 on test. A second note in the protocol records a fix made after the freeze: the baseline row crashed on test on a
claim longer than its model's input, the model service was changed to cut such claims, and the baseline was rerun;
the winner's scores were not affected (re-scored rows identical).

<details>
<summary>Per dataset (test, balanced accuracy)</summary>

| | CNN | XSum | MediaS | MeetB | WiCE | REVEAL | ClaimVerify | FactCheck | ExpertQA | LFQA | RAGTruth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AuditGate | 59.5 | 72.3 | 70.8 | 73.0 | 71.0 | 85.9 | 70.5 | 75.1 | 58.1 | 81.0 | 73.8 |
| MiniCheck-DeBERTa-L | 64.2 | 71.0 | 69.3 | 72.7 | 69.4 | 87.3 | 75.6 | 73.0 | 58.9 | 83.9 | 78.8 |
| Off-the-shelf NLI model | 51.3 | 57.6 | 63.8 | 65.5 | 56.4 | 84.5 | 62.2 | 71.2 | 54.7 | 62.7 | 56.0 |

All runs, including the three configurations that lost: [`results/grounding/eval.json`](results/grounding/eval.json).
</details>

### Unsure goes to a person

The product doesn't force every sentence into yes or no. Scores between 0.07 and 0.98 are marked *unsure*; the band was
chosen on `dev` to send at most 25% of sentences to a person. On test it sends **25.2%**, and the sentences it does decide
are right **76.2%** of the time (mean balanced accuracy), against 71.9% when it must decide everything.

### Speed

On a laptop CPU (Apple M2, no GPU), median of three runs:

| Request | Time |
|---|---:|
| The demo example: one short document, a 3-sentence answer | 0.2 s |
| Five documents of 1,000 words, a 10-sentence answer | 16.4 s |

## How it works

```mermaid
flowchart LR
    A[AI answer] --> S[Split into sentences]
    D[Documents] --> C[Cut into passages<br/>of 350 words]
    C --> R[Keep the 8 closest<br/>MiniLM ranker]
    S --> V[Check each sentence<br/>against each passage<br/>fine-tuned DeBERTa]
    R --> V
    V --> P{Best score}
    P -->|0.98 or more| OK[Backed]
    P -->|0.07 or less| NO[Not supported]
    P -->|in between| U[Unsure: a person looks]
```

"Not supported" means the documents don't say it: the sentence may contradict them or simply not be there. Sentences
under three words are skipped.

### Read these before trusting it

- **It makes mistakes, some of them confident.** The demo's own example contains one: the answer says requests need
  "at least four weeks in advance", the handbook says two weeks, and AuditGate marks it backed (score 0.988). Written in
  the handbook's own words ("four weeks before the first day of leave"), the same change is caught (0.11), as are other
  changed numbers in that handbook (30 days, 10 carried-over days, 31 March, all below 0.11). The example was written
  before any result and was left as it is.
- **Some kinds of text are hard.** On news summaries (CNN, 59.5) and answers about expert questions (ExpertQA, 58.1) it is
  not much better than chance; every checker on the leaderboard struggles with ExpertQA.
- **Number-heavy documents are partly unread.** Passages are capped at 350 words, but the model reads at most 512
  tokens. Ordinary prose fits (about 390 tokens); dense figures ("revenue rose 12.4% to $4,312.7M") can run past twice
  that, and the end of such a passage is never checked, although the whole passage is shown as evidence. The benchmark
  score includes this effect.
- **Text without spaces between words is not supported.** Chinese or Japanese answers are refused
  (`unsupported_text`); such documents become one long passage, of which only the start is read.
- **The evidence shown is a passage, not a sentence.** For a short document the passage is the whole document, so the
  highlight doesn't point at the exact line.
- **Training is not exactly repeatable.** The same recipe trained on a cloud GPU reached a held-out loss of 0.363 against
  0.380 on the laptop; the laptop model, which finished first, is the one evaluated.
- English only. Opinions and questions are checked as if they were statements.

## Run it

The trained models are on the Hugging Face Hub: [Jovaz/auditgate-groundedness](https://huggingface.co/Jovaz/auditgate-groundedness)
(answers) and [Jovaz/auditgate-verifier](https://huggingface.co/Jovaz/auditgate-verifier) (science claims). Download them
into `models/grounding-fact` and `models/scifact-pipeline`:

```sh
.venv/bin/hf download Jovaz/auditgate-groundedness --local-dir models/grounding-fact
.venv/bin/hf download Jovaz/auditgate-verifier --local-dir models/scifact-pipeline
```

[docs/MODELS.md](docs/MODELS.md) explains how to rebuild them instead (about 4.5
hours for three epochs on an Apple M2 with 16 GB, or about an hour on a free cloud T4 GPU).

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

The API has no authentication, so it only listens on your own machine by default. Put a proxy with authentication in front
before exposing it. Hourly limits per visitor and in total can be set with `--visitor-checks-per-hour` and
`--total-checks-per-hour`.

## API

`POST /v1/check {"documents": [{"id": "…", "text": "…"}], "answer": "…"}` returns a decision for every sentence, its
score and the passage behind it, with character offsets into the document. Up to 20 documents, 100,000 characters in
all, and an answer of up to 4,000 characters and 30 sentences. `POST /v1/document?purpose=evidence` extracts the text of a
TXT, Markdown, PDF or Word file. Records keep hashes instead of the submitted text unless you choose otherwise. Full
reference: [docs/API.md](docs/API.md).

## Checking scientific claims

The second mode (`POST /v1/audit`, tab "Check science claims") takes a text, splits it into claims, searches 5,183
biomedical abstracts for evidence and decides **ALLOW**, **BLOCK** or **REVIEW** for each claim. Missing evidence is never
treated as contradiction: a claim with no evidence can only end in REVIEW.

| | SciFact (300 scientific claims) | | Climate-FEVER (1,535 claims, not used in training) | |
|---|---:|---:|---:|---:|
| | **Version 1** | **Version 2** | **Version 1** | **Version 2** |
| Right decision, REVIEW included | 54.7% | **70.0%** | 45.1% | **48.3%** |
| Sent to review | 70.0% | **50.7%** | 76.9% | **71.7%** |
| Wrongly allowed, share of all claims | 3.0% | 4.3% | 2.8% | 4.6% |
| Wrongly blocked, share of all claims | 4.7% | 5.3% | 8.7% | 8.2% |
| Wrong when it does decide | 25.6% | 19.6% | 49.7% | 45.2% |

The protocol and selection rules were also written [before the held-out runs](docs/EVALUATION_PROTOCOL.md). On SciFact
about 1 in 5 automatic decisions is wrong; outside biomedical text almost half are. Version 2's design was made after
version 1's held-out results were known, so its numbers are weaker evidence than a first look. Details:
[docs/MODELS.md](docs/MODELS.md).

To use your own collection, pass a JSONL file with one document per line:
`{"document_id": "…", "title": "…", "passages": [{"text": "one sentence"}]}`.

**Searching the web (experimental).** With `TAVILY_API_KEY` set (for Docker, in a git-ignored `.env` file), this mode can
look for evidence on the web instead. Each claim is then **sent to Tavily**, a paid search service; the accuracy of this
mode hasn't been measured.

## Repository

| Path | Contents |
|---|---|
| `src/` | Rust service: `grounding.rs` (answer checking), `pipeline.rs` and `policy.rs` (science claims), `server.rs` |
| `model_service/` | Python service that runs the models |
| `config/` | Policies and pinned model versions |
| `demo/` | The demo page |
| `eval/`, `results/` | Training, benchmark scripts and recorded results, including what didn't work |
| `deploy/` | Files for a Hugging Face Space and model cards (not published) |
| `src/legacy.rs`, `src/tacer/`, `frontend/` | The earlier web pipeline and its Streamlit page, no longer maintained |

Tests: `cargo test` needs no models. `cargo test -- --ignored` needs the model service and the trained models; one of
those tests also needs a classifier that is no longer available. Python checks: `eval/test_grounding_metrics.py`,
`eval/test_grounding_loss.py`, `model_service/test_truncation.py`.

Not built: detection of personal data, prompt injection or toxicity; authentication; metrics.

## License

MIT. The models and datasets have their own licences: [docs/MODELS.md](docs/MODELS.md). LLM-AggreFact (CC BY-ND 4.0,
gated) is not redistributed; scoring it needs your own access.
