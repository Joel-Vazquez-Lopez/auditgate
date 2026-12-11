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
  saved); the log ends during epoch 2 with no error message. Cause not yet checked (suspect memory);
  epochs 2–3 must be re-run or the epoch-1 checkpoint used and documented.
- Retrieval cache produced for SciFact calib/test and Climate-FEVER. eval_verification.py, eval_relevance.py,
  run_e2e.py written but NOT yet run: there are no held-out results yet.
