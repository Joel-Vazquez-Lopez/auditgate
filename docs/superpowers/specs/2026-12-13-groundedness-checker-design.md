# AuditGate as a groundedness checker for AI answers: design

Date: 2026-12-13. Status: approved direction ("cook, i trust you"); this document fills in the how.

## Intent

AuditGate today checks scientific claims against 5,183 biomedical abstracts. The result is careful but not impressive:
outside biomedicine it is near chance, and the demo mostly answers REVIEW. The owner wants something solid that can be
shown: someone tries the demo for two minutes, someone technical reads the README and the numbers.

New purpose: **check whether an AI assistant's answer is backed by the documents it was given.** The user supplies the
documents and the answer; AuditGate marks each sentence of the answer as backed, not backed, or unsure, and shows the
passage it relied on. Because the documents come with the request, the evidence is always on topic, which removes the
weakness of version 2. Companies that build chatbots on their own files need this check.

## Goals

1. **API**: one call, `POST /v1/check`, takes documents and an answer, returns a decision per answer sentence with its
   evidence, and an overall decision.
2. **Demo page**: a new default mode, "Check an AI answer": documents on one side, the answer on the other, each answer
   sentence coloured by its decision; clicking a sentence highlights the passage it relied on.
3. **Model**: our own verifier, fine-tuned from a DeBERTa-v3-base NLI model on MiniCheck's public training data.
4. **Proof**: results on the LLM-AggreFact test set, measured the same way as its published leaderboard, in a README
   table next to published checkers; plus checking speed on an ordinary CPU.
5. The science-claim checker keeps working as a second mode (`POST /v1/audit` and the demo's second mode unchanged).

## Non-goals

- Beating 7B+ models or GPT-4. The aim is to match published checkers of similar size (~70–73) while being small, local,
  fast, and showing evidence.
- Splitting sentences into atomic facts with a language model; span-level (sub-sentence) marking; languages other than
  English.
- Hosting. A separate step after this (free options only: free Gradio Space or a laptop tunnel). This design must keep
  that possible: base-size models only, CPU inference must stay usable.

## Anti-goals (failure even if it works)

- Any choice (model, chunking, threshold, epoch) made by looking at the LLM-AggreFact **test** set. Test is run once,
  after the choices are frozen and written down.
- Per-dataset thresholds in the headline number. The leaderboard's main table uses one fixed threshold across all 11
  datasets; ours uses one threshold chosen on dev. Anything else is reported separately and labelled.
- Redistributing LLM-AggreFact (CC BY-ND 4.0, gated). Only scores and our predictions' summary are committed; the data
  stays in git-ignored `data/`.
- Hiding weak datasets. The table shows all 11 per-dataset scores, not only the average.

## Data and licences

| Use | Data | Licence | Access |
|---|---|---|---|
| Train | `lytang/C2D-and-D2C-MiniCheck` (7,076 C2D + 7,319 D2C claim/document pairs, binary label) | MIT | open; already downloaded to `data/groundedness/` |
| Select (dev) | `lytang/LLM-AggreFact` split `dev` | CC BY-ND 4.0 | gated: the owner must accept the terms on Hugging Face (account Jovaz) |
| Test | `lytang/LLM-AggreFact` split `test` (11 datasets) | CC BY-ND 4.0 | same |

Base models: `cross-encoder/nli-deberta-v3-base` (Apache-2.0, already pinned as `nli-generic`) and
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT, already pinned as `nli-fact`). No ANLI training here (CC BY-NC).

Published reference points (LLM-AggreFact test, balanced accuracy, single threshold, from the MiniCheck paper Table 2
and the leaderboard on 2026-12-13): SummaC-ZS 67.9, AlignScore 70.4, MiniCheck-DeBERTa-v3-L 72.6, MiniCheck-RoBERTa-L
72.7, MiniCheck-Flan-T5-L 74.7 (paper) / 75.0 (leaderboard), FactCG-DeBERTa-L 75.6, GPT-4 75.3, Bespoke-MiniCheck-7B
77.4, best entry 79.5. Note that the current leaderboard has 11 datasets (it added RAGTruth); the paper's table has 10.
Compare with the leaderboard's 11-dataset average and say so.

## Decisions

### What a decision means here

The verifier is **binary**: P(supported by the documents). Not supported covers both contradicted and absent; the
training data does not tell them apart, so the page and the API do not either. Wording: "Not supported by the
documents".

Per answer sentence, with two thresholds `t_low < t_high` from the policy:

- `p >= t_high` → **ALLOW** ("Backed by the documents")
- `p <= t_low` → **BLOCK** ("Not supported by the documents")
- otherwise → **REVIEW** ("Unsure")

Overall: BLOCK if any sentence is BLOCK, else REVIEW if any is REVIEW, else ALLOW. Sentences with no checkable content
(empty after trimming, or under 3 words) are skipped and reported as `skipped`, not decided.

Note the flip from the science checker: there, missing evidence could only give REVIEW; here, an answer sentence the
documents do not back is the failure being caught, so it is BLOCK.

### Benchmark protocol

- Each LLM-AggreFact row is (document, claim, label). The claim is checked as one sentence; no sentence splitting.
- **Headline metric**: balanced accuracy per dataset with one binary threshold `t` (supported iff `p >= t`), then the
  unweighted mean over the 11 datasets, as the leaderboard does. `t` is chosen on dev to maximise the dev mean BAcc.
- **Abstention metric** (ours, not on the leaderboard): with `t_low`/`t_high` chosen on dev so that REVIEW is at most
  25% of dev claims while maximising BAcc on decided claims: report REVIEW share and BAcc on decided claims, per dataset
  and mean. This shows what the REVIEW band buys.
- Also report: the untrained base model (`nli-generic`, entailment probability) through the same pipeline, as the
  "before" row; and seconds per claim on CPU (Apple M2, 1 thread pool, `AUDITGATE_DEVICE=cpu`) for one fixed long and
  one fixed short example set from dev.
- Write these rules into `docs/EVALUATION_PROTOCOL.md` (new section) and commit them **before** the first dev run.
- Candidates are frozen in the protocol before dev, and the winner and its thresholds are committed before the single
  test run.

### Candidates (chosen on dev)

Two axes, at most 4 candidates:

- Base: `nli-generic` vs `nli-fact`.
- Evidence: **chunks** vs **top sentences**.
  - Chunks: split the documents into windows of whole sentences up to ~350 words, consecutive windows overlapping by
    one sentence; score every (chunk, claim) pair; the sentence's score is the max; the evidence shown is that chunk.
    This is how MiniCheck handles long documents.
  - Top sentences: rank all document sentences by the existing relevance model (`msmarco-minilm`), take the top 5 in
    document order as one premise. Cheaper (one verifier call per claim) but may miss evidence. The evidence shown is
    those 5 sentences, which may come from several documents (hence `evidence` is a list, below).
- Cost cap, part of both candidates and fixed before dev: when a request has more than 8 chunks, only the 8 chunks
  ranked highest by `msmarco-minilm` against the answer sentence are verified (chunk method). Target on CPU (Apple M2):
  the built-in demo example under 5 s, and a request of 5 documents of 1,000 words with a 10-sentence answer under
  30 s. Speed is reported, not used to choose among candidates; if the winner misses the target, the cap is lowered
  for the product and the README says so.

Training (both bases): 14.4K pairs, 95/5 split of the MiniCheck data for epoch choice by held-out loss (the 5% is drawn
once with a fixed seed and saved), max length 512, up to 3 epochs, same optimiser settings as `eval/train_verifier.py`
unless memory forces smaller batches. Training pairs are used as given, (document, claim) truncated to 512 tokens:
MiniCheck's training documents are already about one chunk long, so no chunking at training time.

Temperature: not needed for the binary decision; thresholds absorb calibration.

### API

`POST /v1/check`

```json
{ "documents": [ { "id": "optional", "title": "optional", "text": "..." } ], "answer": "..." }
```

Limits: 1–20 documents, all documents together at most 100,000 characters, answer at most 4,000 characters and at most
30 sentences; 413/400 with JSON errors otherwise, same style as `/v1/audit`. Same concurrency slots and hourly limits
as `/v1/audit`. Document ids default to `doc-1`, `doc-2`, …

Response:

```json
{
  "id": "...", "created_at": "...", "stored": true,
  "decision": "ALLOW|REVIEW|BLOCK",
  "sentences": [
    { "index": 0, "text": "...", "start": 0, "end": 42,
      "decision": "ALLOW|REVIEW|BLOCK|skipped", "score": 0.93,
      "evidence": [ { "document_id": "doc-1", "text": "chunk or sentence", "start": 120, "end": 860 } ] }
  ],
  "policy_version": "...", "model": { "name": "...", "revision": "..." },
  "timings": { "total_ms": 0, "verify_ms": 0 }
}
```

`evidence` is a list of passages in the order they appear (one chunk for the chunk method; up to 5 sentences, possibly
from several documents, for the top-sentences method). `start`/`end` are character offsets (Unicode scalar values) into the answer and into that document's `text`, so the
page can highlight without searching. The audit store records it like `/v1/audit` (hashed by default: no document or
answer text stored).

A CLI subcommand `check-claims` (JSON Lines in: `{id, document, claim}`; out: `{id, score}`) runs the benchmark through
the Rust pipeline, like `audit-claims` does today. The evaluation script compares the Rust scores against a direct
Python scoring of the same pairs (the existing mirror check); mismatches must be 0.

### Policy file

New `config/policy.grounding.v1.json` with `"mode": "grounding"`, the verifier name, the evidence method and its
parameters (`chunk_words`, `overlap_sentences`, or `top_sentences`), `t`, `t_low`, `t_high`, and notes on how they
were chosen. The server loads it with a new option `--grounding-policy` (default `config/policy.grounding.v1.json`);
the existing `--policy` stays for the science checker.

### Model service

The verifier is registered as `grounding-<base>` in `config/models.v1.json` with `"kind": "nli"` and labels
`["unsupported", "supported"]`. The service returns `p(supported)` for a batch of (premise, hypothesis) pairs; batching
all chunks of one request in one call. Whether that is a new endpoint or the existing `/v1/verify` with a 2-label
model is left to the builder, as long as the existing science checker's responses do not change.

### Demo page

Mode switch at the top: **Check an AI answer** (default) | **Check science claims** (the existing page).

```
[ Check an AI answer ] [ Check science claims ]

 Documents                         | Answer to check
 ┌──────────────────────────────┐  | ┌──────────────────────────────┐
 │ paste text, or Open file…    │  | │ paste the assistant's answer │
 │ + Add another document       │  | └──────────────────────────────┘
 └──────────────────────────────┘  | [ Check the answer ]  Try an example
                                   |
 Result: 1 of 4 sentences not supported → BLOCK
 The answer, sentence by sentence:  ██ backed  ██ not supported  ██ unsure
 Clicking a sentence scrolls the documents panel to its evidence and highlights it.
```

Files: same upload endpoint as today (TXT, MD, PDF, DOCX). One built-in example: a short policy-style document and an
answer with one supported, one unsupported and one wrong-number sentence; it must give that result with the trained
model (checked in a test with live models, `#[ignore]`d like the others).

Visual style: keep the existing page's look; the new mode reuses its colours for ALLOW/REVIEW/BLOCK.

### README and docs

README leads with the new purpose, a screenshot of the new mode, and the results table: our model (before/after
training), the reference points above with sizes, per-dataset scores in a collapsible block, the abstention numbers,
and CPU speed. The science checker moves to a section "Second mode: scientific claims" with its existing table.
`docs/API.md` documents `/v1/check`. `docs/MODELS.md` adds the grounding verifier. `docs/DEVLOG.md` gets the dated
results.

### Builder's calls recorded on 2026-12-13 (owner may overrule)

- **No access to LLM-AggreFact yet** (gated; the owner was asked to accept the terms). Everything not tied to the
  benchmark comes first in the plan: API, demo, training. No fallback: the held-out 5% of MiniCheck data is used only
  for epoch choice, never to choose candidates or thresholds. If access never comes, no benchmark numbers are
  published and the README says the model is unmeasured on the benchmark.
- **Thresholds**: `t_low`/`t_high` chosen for the abstention metric are the product thresholds; `t` is used for the
  leaderboard comparison only.
- **Limits**: `/v1/check` and `/v1/audit` share one hourly bucket per visitor and one total bucket.
- **Sentence offsets**: add a variant of `split_sentences` that keeps character offsets; the existing one stays.
- **If the result is weak**: the test result is published whatever it is. The README leads with the answer checker if
  the 11-dataset mean BAcc is at least 67.9 (SummaC-ZS, the weakest well-known specialised checker in the paper);
  below that, the answer checker is still the demo's default but the README calls it experimental and leads with the
  limits. The off-the-shelf reference row (approach B) gets time only after everything else is done.

## Approaches considered

- **A (chosen): our own verifier, fine-tuned on MiniCheck's public data, inside our Rust pipeline.** Ours end to end,
  comparable to published numbers, small enough for free hosting. Risk: may land below 70.
- **B: use a published checker (e.g. MiniCheck-DeBERTa-L) off the shelf.** Higher score at once, but the core would
  not be ours, it is a large model (slower on CPU, harder to host free), and it adds nothing to show. Not chosen as the
  product; allowed as an extra reference row only if time remains, clearly labelled as someone else's model.
- **C: a large language model as the judge (e.g. Claude through the API).** Strong, but costs money per check and
  cannot run free or locally. Rejected (the owner will not pay for hosting either).

## Constraints

- Hardware: Apple M2, 16 GB, MPS for training; inference must work on CPU. Expect training of ~1–2 h per candidate;
  run long jobs in the background, one model process at a time.
- Keep `/v1/audit`, its tests and its results unchanged.
- Existing conventions: Rust tests with `--stub-models` for API tests; live-model tests `#[ignore]`d; JSON errors with
  codes; hashed privacy by default; commits end with the Co-Authored-By line.

## Left to the builder

- Module layout in Rust (new module vs extending `pipeline.rs`), exact error codes for the new limits, the model
  service endpoint shape, batch sizes, and the stub model's behaviour for `/v1/check` tests (e.g. word overlap).
- Sentence splitting reuses `split_sentences`.
- Exact example texts for the demo.
