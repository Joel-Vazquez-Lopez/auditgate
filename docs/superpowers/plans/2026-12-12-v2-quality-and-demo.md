# Version 2 quality and demo: implementation plan

**Goal:** a verifier trained on pipeline-like evidence (adopted only if better on `calib`), a real demo page, and a
README describing what runs. **Spec:** `docs/superpowers/specs/2026-12-12-v2-quality-and-demo-design.md`.
**Execution:** native, in order, with a commit per task.

## Global constraints
- Train on `fit`, select on `calib`; never read SciFact dev or Climate-FEVER while choosing.
- Until `results/v1/e2e_heldout.log` is complete: no changes to `target/release`, `model_service/`,
  `eval/common.py`, `eval/run_e2e.py`, `config/models.v1.json`, and no GPU work.

## Review focus
- A gold document whose rationale was not selected has no reliable label → excluded from training.
- Submitted text or evidence containing HTML → shown as text, never executed (demo).
- Model service down → the demo shows the error, never a decision.
- Empty input → a message, no request.
- `--stub-models` → a visible "not real verification" warning in the demo.

## Tasks
- [x] **1. Training data.** Create `eval/premises.py`: `select(claim, sentences, k=3) -> list[int]` (word overlap,
  same order as `src/pipeline.rs`) and `build(split) -> list[dict]` (rows as in `scifact_pairs_*`, plus `kind`).
  Test `eval/test_premises.py`: selection equals the Rust engine's on every cached `calib` document; labels follow
  the rule above; no `test` claim appears. Output `data/eval/scifact_pipeline_pairs_{fit,calib}.jsonl`.
- [ ] **2. Record version 1 held-out results** in `docs/DEVLOG.md`; commit `results/v1/e2e.json`.
- [ ] **3. Retrain.** `eval/train_verifier.py --recipe pipeline`: 3-class head, clean plus pipeline pairs, early
  stopping on `calib` pipeline-pair loss. Output `models/scifact-pipeline`; register in `config/models.v1.json`.
- [ ] **4. Select on `calib`.** Fit the temperature on `calib` pipeline pairs; run `lexical_pipeline` and
  `msmarco_pipeline`; apply the protocol rule against `lexical_scifact3`. Log the protocol addition first. Commit the
  frozen policy, then run the held-out sets once (disclosed as a second look).
- [ ] **5. Policy.** The winner replaces `config/policy.v1.json`; `tests/api.rs` still passes.
- [ ] **6. Demo.** `demo/index.html`, served by `src/server.rs`; check all review-focus cases in a browser.
- [ ] **7. README** with diagram, results of both versions, limits, quick start; add `docs/MODELS.md`.
- [ ] **8. Final check:** all tests, live run of the demo examples, whole-branch review.
