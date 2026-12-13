# Development log

## 2026-12-11: from V0.1 to v1 (branch `dev`)

- Preserved V0.1 on `release/v0.1`; all work on `dev`.
- Inventory: the earlier SciFact verifier weights are not recoverable (never committed, not on disk). Its
  recipe replaced the 3-class NLI head of `cross-encoder/nli-deberta-v3-base` with a new 2-class head, so it
  could not output "not enough information" and was only evaluated on gold evidence (0.872 accuracy,
  2 classes). Likely reason it was never integrated into the 3-way runtime.
- The DistilBERT verifiability classifier needs ClaimBuster/Claimify raw data that are not in the repository.
- Earlier TACER results were reported and tuned on SciFact dev; none of that tuning is reused.
- Protocol fixed in `docs/EVALUATION_PROTOCOL.md` before any held-out evaluation.
- Rust core v1 (policy, pipeline, model trait + stub, audit store, HTTP API, CLI) committed; 26 unit tests pass,
  6 tests that need the live model service are marked ignored.
- Model service rewritten around a lazy registry (config/models.v1.json, pinned Hub revisions); new
  /v1/relevance and /v1/verify endpoints; legacy endpoints kept.
- Verifier training: the first attempt (batch 8, 320 tokens) ran out of MPS memory on the 16 GB M2. Retried
  with batch 4 × accumulation 2, 256 tokens. 3-class run: calib loss 1.883 → 0.515 after epoch 1 (checkpoint
  saved). Correction: the run had not stopped, it was still training. Both runs completed 3 epochs; the
  checkpoint with the lowest calib loss was kept (epoch 1 in both, later epochs overfit):
  3-class 1.883 → 0.515 / 0.531 / 0.608; 2-class 0.959 → 0.346 / 0.384 / 0.462.
- Retrieval cache produced for SciFact calib/test and Climate-FEVER. eval_verification.py, eval_relevance.py,
  run_e2e.py written but NOT yet run: there are no held-out results yet.

## Product brief (adopted 2026-12-11)

Two modes: **Text** (full-text audit with sentence locations) and **Audio** (recorded audio → local Faster
Whisper transcript → the same engine; claims keep segment timestamps; transcription confidence is a separate
field that can only lead to REVIEW, never to BLOCK). Constraints: reports name the evidence source; claims
outside the corpus are honest REVIEW ("not covered"); non-English claims are translated or marked "unsupported
language", never verified badly; claim locations come from the source sentence or segment. Recordings are
processed in a temp dir and deleted; nothing is retained without opt-in. Order: evaluated text engine and
report first, then recorded audio; live streaming out of scope.

## 2026-12-12: first held-out results (version 1) and version 2

- Version 1 (`lexical_scifact3`), held out: SciFact accuracy 0.547, review 0.700, false allow 0.030, false block 0.047;
  Climate-FEVER 0.451 / 0.769 / 0.028 / 0.087. All runs: `results/v1/e2e.json`.
- Why it abstained so much: on `calib`, 40 of the 56 decidable claims sent to REVIEW had the right sentences selected, but
  the verifier, trained on hand-picked rationales, was unsure. 14 of 15 wrong decisions came from non-gold documents.
- Version 2: same recipe plus run-time-like premises. Four candidates, rules fixed first; all four beat version 1 on
  `calib`. Winner `v2_msmarco_generic`: SciFact 0.700 / 0.507 / 0.043 / 0.053; Climate-FEVER 0.483 / 0.717 / 0.046 / 0.082.
- Costs of version 2: more claims wrongly allowed out of domain, insufficient-evidence claims blocked 10.7% (version 1:
  7.1%) on SciFact, and more decisions when only distractors remain (27% against 13%).
- The FEVER-pretrained base had a lower calib loss (0.425 against 0.506) but did not win: pair-level loss did not
  predict the end-to-end review rate.
- Version 1 ablations, finished 2026-12-13 (accuracy / review / false allow / false block): `nli_scifact3` SciFact
  0.537 / 0.723 / 0.037 / 0.030, Climate-FEVER 0.461 / 0.775 / 0.025 / 0.079; `msmarco_generic` 0.537 / 0.800 / 0.010 /
  0.013 and 0.451 / 0.824 / 0.033 / 0.048; `msmarco_scifact2` 0.413 / 0.877 / 0.000 / 0.057 and 0.398 / 0.855 / 0.000 /
  0.093. None comes near version 2. The untrained `msmarco_generic` makes the fewest errors but sends 80% to review.
- Web evidence returns as an optional mode of the new engine; it uses the search service's excerpts and opens no pages.
