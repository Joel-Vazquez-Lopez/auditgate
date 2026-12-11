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
