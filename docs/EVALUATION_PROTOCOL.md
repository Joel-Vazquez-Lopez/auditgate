# AuditGate evaluation protocol (v1)

Written and committed **before** any held-out result was computed. Changes after that point are listed at
the end with their reason.

## Data and splits

| Split | Source | Use |
|---|---|---|
| `fit` | SciFact train claims whose id is in `data/tacer/splits/train_claim_ids.json`, plus NEI train claims with `sha1(id) % 5 != 0` | training only |
| `calib` | SciFact train claims in `data/tacer/splits/validation_claim_ids.json`, plus NEI train claims with `sha1(id) % 5 == 0` | temperature scaling, threshold selection, model selection |
| `test-id` | SciFact **dev** (300 claims), BM25 over the full 5,183-abstract corpus | held-out, in-domain. Run once per frozen configuration. |
| `test-ood` | Climate-FEVER (1,535 claims, Wikipedia evidence) | held-out, out-of-domain. Never used for training or tuning. |

SciFact test has no public labels and is not used. The existing split ids are reused so that the earlier
TACER experiments and these share a training/validation boundary. Caveat: earlier TACER work (results/tacer)
reported and tuned on SciFact dev. Nothing from that work (thresholds, TACER models) is reused here, so
SciFact dev is still held out for the components in this protocol.

Dataset versions: SciFact `release/latest/data.tar.gz`, sha256 `11c62128…c196d76be`; Climate-FEVER
`tdiggelm/climate_fever` on the Hugging Face Hub (revision recorded in each result manifest).

## Labels

Claim level: SciFact SUPPORT → `supported`, CONTRADICT → `contradicted`, no evidence → `insufficient_evidence`
(claims whose evidence documents disagree → `conflicting`). Climate-FEVER SUPPORTS / REFUTES /
NOT_ENOUGH_INFO / DISPUTED → `supported` / `contradicted` / `insufficient_evidence` / `conflicting`.

Expected decision: `supported` → ALLOW, `contradicted` → BLOCK, everything else → REVIEW.

Pair level (verifier): premise = gold rationale sentences of one evidence set, in document order, label = the
claim's label for that document. NEI pairs: for each claim, up to two non-rationale sentences from cited
documents (deterministic choice: lowest sentence indices not in any rationale). Climate-FEVER: each
(claim, evidence sentence) pair with its evidence label.

## Questions and metrics

1. **Retrieval:** gold-document Recall@1/3/5/10 of BM25 (`test-id`).
2. **Relevance:** can a gate keep paraphrased evidence and reject unrelated passages? Recall on gold rationale
   sentences (SciFact) and on SUPPORTS/REFUTES evidence (Climate-FEVER, paraphrase-heavy); false-accept rate
   on (a) sentences from other claims (unrelated) and (b) non-rationale sentences of BM25-retrieved
   non-evidence documents (topical distractors). Gate thresholds are chosen on `calib` for gold-rationale
   recall ≥ 0.90.
3. **Verification:** accuracy and macro-F1 (3 classes; also 2-class SUPPORT/CONTRADICT for comparison with
   the earlier 0.872), on gold evidence.
4. **Calibration:** ECE (15 equal-width bins, top-label), multi-class Brier score and NLL, before and after
   temperature scaling fitted on `calib`.
5. **End to end:** false-allow rate (ALLOW when gold ≠ supported), false-block rate (BLOCK when gold ≠
   contradicted), the share of `insufficient_evidence` claims that were blocked (must stay near 0),
   review rate, decision accuracy, and risk–coverage curves (risk = wrong decisions among ALLOW/BLOCK,
   coverage = share not sent to REVIEW).
6. **Robustness:** verification on unrelated evidence (claim paired with another claim's evidence: correct
   answer is NEI / no BLOCK), and the end-to-end decision when only distractors are retrieved.
7. **Generalisation:** every frozen configuration is also run on `test-ood`.
8. **Cost:** per-claim latency (p50/p95) and peak resident memory of the model service, on the reference
   machine.

## Decision rule selection

Policy thresholds (`support`, `contradiction`, relevance) are chosen on `calib` only:
the smallest thresholds whose false-allow and false-block rates are each ≤ 5% on `calib`. If no threshold
meets the target, the most conservative one is used and this is reported. The selected policy file is
versioned and frozen before it touches `test-id` or `test-ood`.

## Baselines and ablations

- Verifier: generic NLI (runtime), fact-oriented NLI (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), the
  earlier 2-class SciFact recipe (reproduced), and a 3-class SciFact fine-tune that keeps the NLI head.
- Relevance: none, lexical coverage (V0.1), MS-MARCO cross-encoder, NLI-based (1 − p(NEI)).
- Calibration: none vs temperature scaling.
- Policy: V0.1 rule vs calibrated, evidence-aware rule with a conflict state.

## Rules

- No threshold, model or prompt is chosen by looking at `test-id` or `test-ood`.
- Every run writes a manifest (git commit, model ids and revisions, dataset hashes, configuration, machine).
- Negative results and failed attempts are kept in `results/v1/` and `docs/DEVLOG.md`.

## Changes after the protocol was fixed

2026-12-12, before any held-out metric was computed (an interrupted run had cached some generic-NLI logits;
no metric was derived from them). These make ambiguous points explicit:

- False-allow and false-block rates are shares of **all** claims in a split. The rates conditional on the
  claims where the error is possible are reported next to them.
- Among threshold pairs (grid 0.51–0.99, step 0.01) that meet both 5% targets on `calib`, the pair with the
  lowest review rate is selected; ties go to the highest thresholds. The fallback when no pair qualifies is 0.99/0.99.
- The **primary configuration** is the one that meets the targets on `calib` with the lowest review rate there
  (ties: higher `calib` decision accuracy). All others are reported as ablations. V0.1 keeps its fixed thresholds.
- All frozen policies are committed before the first end-to-end held-out run.
- `calib` also selected the verifier checkpoint (early stopping) and the temperature, so `calib` figures are
  optimistic and are never reported as performance.

2026-12-12, after the `calib` runs and before any end-to-end held-out run. Pair-level held-out results
(`verification.md`, `relevance.md`) were already known but play no part in the selection:

- **Primary configuration: `lexical_scifact3`** (review rate 0.667 on `calib`; `msmarco_scifact3` 0.685, a
  difference of 3 of 165 claims). Its relevance threshold is 0, because keeping 90% of gold sentences with word
  overlap leaves no usable cut-off: it ranks sentences (top 3 per document) but rejects nothing.
- Frozen policies: `results/v1/policies/`.

### Version 2 (written 2026-12-12, before any version 2 model was trained)

Held-out results of version 1 were already known, so **version 2 is a second look at the test sets**, and its
held-out numbers are weaker evidence than version 1's. To limit this, everything below is fixed in advance.

- Change: the verifier is trained on `fit` with run-time-like premises added (`eval/premises.py`): the top 3 sentences
  of BM25 results, including topical documents labelled `insufficient_evidence`.
- Candidates, and no others: verifier base {`nli-generic`, `nli-fact`} × relevance {`lexical`, `msmarco`}.
  Early stopping and the temperature use `calib` pipeline pairs.
- `nli-fact` was pre-trained on FEVER (Wikipedia claims). Climate-FEVER also uses Wikipedia evidence, so
  `test-ood` is less out-of-domain for it.
- Selection on `calib`: the version 1 rule, plus a guard: the share of `insufficient_evidence` claims that are blocked
  must not exceed version 1's (4 of 64).
- Version 2 is adopted only if the winner's review rate on `calib` is below version 1's (0.667). Otherwise version 1
  stays and the attempt is reported.
- Only the winner is run on the held-out sets, once.
- Clarified before any version 2 `calib` run: the guard is applied while choosing thresholds (pairs that break it are
  not eligible), and the relevance thresholds are version 1's, unchanged.
- **Winner, recorded before its held-out run: `v2_msmarco_generic`** (review rate on `calib` 0.539; `v2_msmarco_fact` 0.570,
  `v2_lexical_generic` 0.582, `v2_lexical_fact` 0.600, version 1 0.667). It meets the adoption rule.

## Groundedness benchmark: LLM-AggreFact (written 2026-12-13, before any run on it)

A separate task: does a document support a claim? Used for `POST /v1/check`
(design: `docs/superpowers/specs/2026-12-13-groundedness-checker-design.md`). Nothing from the SciFact protocol above
changes.

- **Data.** Train: MiniCheck's C2D + D2C pairs (`lytang/C2D-and-D2C-MiniCheck`, MIT), 5% held out with seed 13
  (`results/grounding/heldout_ids.json`) for epoch choice only. Selection: LLM-AggreFact `dev`. Test:
  LLM-AggreFact `test` (11 datasets), CC BY-ND 4.0, gated, never committed.
- **Unit.** Each row (document, claim, label) is scored as one claim through the Rust pipeline
  (`auditgate check-claims`); the claim is not split.
- **Headline metric.** Balanced accuracy per dataset at one threshold `t` (supported iff score ≥ `t`), then the
  unweighted mean over datasets, as on the leaderboard. `t`: grid 0.01–0.99, step 0.01, maximising the `dev` mean;
  ties go to the value closest to 0.5.
- **Abstention metric.** Pairs `t_low ≤ t ≤ t_high` on the same grid with a `dev` REVIEW share (unweighted mean over
  datasets) of at most 25%, maximising the `dev` mean balanced accuracy on decided claims; ties go to the smaller
  REVIEW share, then to the narrower band. These are the product thresholds. Reported on test: REVIEW share and
  balanced accuracy on decided claims, per dataset and mean.
- **Candidates, and no others:** verifier {`grounding-generic`, `grounding-fact`} × evidence {chunks of 350 words,
  top 8 chunks by `msmarco-minilm`; top 5 sentences by `msmarco-minilm`}: `generic_chunks`, `generic_top5`,
  `fact_chunks`, `fact_top5`. Reported but not eligible: `base_chunks`, the untrained `nli-generic` with chunks,
  scored by its entailment probability.
- **Winner:** the highest `dev` mean balanced accuracy at `t` (ties: `generic` before `fact`, `chunks` before
  `top5`). Its policy (`config/policy.grounding.v1.json`) and its name are committed here before the test run. Only
  the winner and `base_chunks` are run on test, once.
- **Checks.** For 200 fixed `dev` rows per candidate, scores computed directly in Python (same chunking, same models)
  must match the Rust scores within 1e-4. Speed: median of 3 runs of `/v1/check` with the model service on CPU, for the
  demo example and for 5 documents of about 1,000 words with a 10-sentence answer.
- **Comparison.** Published scores are copied with their source and date: MiniCheck paper Table 2 (10 datasets) and
  the LLM-AggreFact leaderboard on 2026-12-13 (11 datasets). Our headline is the 11-dataset mean. No per-dataset
  thresholds in the headline.
- **Reading the result.** It is published whatever it is. If the test mean is below 67.9 (SummaC-ZS), the README calls
  the answer checker experimental.
- **Amendment (2026-12-13, 22:50, before any `dev` score was read).** Selection uses a fixed sample of `dev`: at most
  600 rows per dataset, drawn with seed 13 (`--per-dataset 600`, 6,208 of 30,420 rows); `t`, the band and the winner
  are chosen on it by the rules above, and the mirror check takes its 200 rows from it. Reason: on this laptop the
  verifier scores about 3.4 pairs a second whatever the batch size, so full `dev` would take about 4 hours per
  candidate; the headline is an unweighted mean over 11 datasets, so RAGTruth's 15,340 rows add time far more than
  precision. 400 rows of `generic_chunks` scored while measuring speed were deleted unread. `test` is still scored
  in full.
- **Groundedness winner (frozen 2026-12-14, 01:58, before any `test` run):** `fact_chunks`, policy
  `grounding-v1.0+fact_chunks` in `config/policy.grounding.v1.json`: `t` = 0.78, band `t_low` = 0.07,
  `t_high` = 0.98. Dev sample (6,208 rows) mean balanced accuracy: `fact_chunks` 71.5, `fact_top5` 71.0,
  `generic_top5` 70.4, `generic_chunks` 70.1; `base_chunks` 62.4 (not eligible). Every candidate's 200-row mirror
  check matched within 1e-15. Next and only `test` run: `fact_chunks` and `base_chunks`.

**Note (2026-12-14, written after the test runs).** The first `base_chunks` test run stopped at about row 7,700: a claim
longer than `nli-generic`'s 256-token input made tokenisation fail ("Sequence to truncate too short"). After the freeze,
the model service was changed to cut such a claim instead of failing (commit `023e50e`, test
`model_service/test_truncation.py`), and `base_chunks` was run on test again, in full; its partial first run was not
used. `fact_chunks` (512 tokens) never reached that path: its test scores come from the service before the change, and
30 of its test rows re-scored after the change were identical. The 200-row Python mirror check was run on `dev` for
every candidate; on test it was run for both rows but not recorded in `eval.json`.

