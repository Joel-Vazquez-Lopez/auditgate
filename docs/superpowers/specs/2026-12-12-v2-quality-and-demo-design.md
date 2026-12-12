# Version 2: better decisions and a demonstrable system

**Why.** Show that AuditGate knows when not to decide. The audience (recruiters, panel, users) is still open, so the
demo, the evaluation and "run it yourself" must each stand on their own.

**Findings (SciFact calib, `lexical_scifact3`, 165 claims).** 15 of 55 committed decisions are wrong, 14 of them
based on a document not annotated as evidence (a few may be annotation gaps). 56 decidable claims go to REVIEW; in 40
the rationale sentence was selected but the verifier was not confident. Hypothesis: the verifier was trained on clean
rationales and sentences of cited documents, but at run time it receives the top 3 sentences of any BM25 result.

## Goals
1. Retrain the verifier on pipeline-like premises, including topical distractors, from `fit` only. Adopt it only if
   it beats version 1 on `calib` under the protocol's selection rule. Otherwise keep version 1 and report the failure.
2. Keep version 1 results unchanged; report version 2 beside them, disclosed as a second look at the test sets.
3. A demo page: paste text; each claim shows ALLOW / REVIEW / BLOCK, evidence sentence, source, confidence and
   reason. Ready-made examples include an honest "not covered".
4. A README describing what runs today: diagram, results table, limits, how to run.

## Non-goals
Audio, live streaming, web retrieval, risk detectors, new corpora.

## Anti-goals
Tuning on held-out data; hiding negative results; a demo that looks certain where the system is not;
presenting stub output as verification.

## Approaches
- **Retrain on realistic evidence (chosen):** targets both error types with the existing recipe and hardware.
- Stricter thresholds only: fewer errors, but even more REVIEW.
- A larger verifier or an LLM judge: perhaps stronger, but slow on a 16 GB M2 and less reproducible.

## Constraints
16 GB M2; local models; SciFact dev and Climate-FEVER never used for training or selection. The held-out version 1
run must finish before the engine binary, model service or evaluation runner change.

## Left to the builder
Number of distractors per claim, demo layout, and wording.
