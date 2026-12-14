# Models and data

The registry is `config/models.v1.json`; every Hub model is pinned to a revision. A policy file names the models it uses.

| Registry name | What it does | Source | Licence | Used by |
|---|---|---|---|---|
| `grounding-fact` | Checks answer sentences against documents | trained here from `nli-fact` | see below | `policy.grounding.v1.json` (answer checking) |
| `msmarco-minilm` | Ranks passages and evidence sentences | `cross-encoder/ms-marco-MiniLM-L-6-v2` | not confirmed, check its Hub page | both default policies |
| `scifact-pipeline` | Science verifier, version 2 | trained here from `nli-generic` | see below | `policy.v2.json` (science claims) |
| `grounding-generic` | Answer verifier kept for comparison (best dev score 70.4 against 71.5) | trained here from `nli-generic` | see below | no |
| `scifact-3class` | Science verifier, version 1 | trained here from `nli-generic` | see below | no |
| `scifact-pipeline-fact`, `scifact-2class` | Verifiers kept for comparison | trained here | see below | no |
| `nli-generic` | Base model and baseline | `cross-encoder/nli-deberta-v3-base` | Apache-2.0 | no |
| `nli-fact` | Base model | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | MIT | no |
| `t5-claims` | Claim extraction, `"extraction": "model"` only | `Babelscape/t5-base-summarization-claim-extractor` | **CC BY-NC-SA 4.0, non-commercial** | no |
| `verifiability-distilbert` | Detects opinions, `"extraction": "model"` only | not available: training data missing | – | no |

## Trained weights are not in the repository

`models/` is git-ignored (about 710 MB per model). Without it, the model service answers 503 for these models and no
decision is made.

**The answer verifier** (`grounding-fact`). Training data: MiniCheck's C2D and D2C sets (14,395 pairs, MIT). Three
epochs take about 4.5 hours on an Apple M2 with 16 GB (90 minutes each; the epoch with the lowest held-out loss is
kept, here epoch 2), or about 18 minutes each on a free T4 GPU:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/hf download lytang/C2D-and-D2C-MiniCheck --repo-type dataset \
  --local-dir data/groundedness/C2D-and-D2C-MiniCheck
.venv/bin/python eval/train_grounding.py --base nli-fact     # models/grounding-fact
```

Held-out loss by epoch on the laptop: 1.098 (untrained), 0.401, **0.380**, 0.459. The same recipe on a Kaggle T4
reached 0.363 at epoch 1; GPU and laptop runs are not bit-identical, and the laptop model is the one evaluated
(`results/grounding/train_fact.json`).

To score LLM-AggreFact yourself, request access to `lytang/LLM-AggreFact` on the Hugging Face Hub (gated, CC BY-ND
4.0), download it to `data/groundedness/LLM-AggreFact`, and follow `eval/run_grounding.py`. It is never committed here.

**The science verifier** (`scifact-pipeline`). Rebuild the data and the verifier (about 40 minutes on an Apple M2):

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python eval/build_datasets.py                      # data/eval/
mkdir -p results/v1/cache && cargo build --release
for split in fit calib; do
  target/release/auditgate retrieve --corpus data/eval/scifact_corpus.jsonl --k 20 \
    --input data/eval/scifact_claims_$split.jsonl > results/v1/cache/retrieval_scifact_$split.jsonl
done
.venv/bin/python eval/premises.py                            # training pairs that look like run-time evidence
.venv/bin/python eval/train_verifier.py --recipe pipeline    # models/scifact-pipeline
```

## Data licences

- MiniCheck training data (`lytang/C2D-and-D2C-MiniCheck`): MIT. LLM-AggreFact: CC BY-ND 4.0, gated; used for
  evaluation only and not redistributed (only aggregate scores are in `results/grounding/`).
- SciFact (training, calibration, in-domain test): claims CC BY 4.0, abstracts ODC-By 1.0 according to the SciFact
  repository. A copy on the Hugging Face Hub states CC BY-NC 2.0. Settle this before publishing trained weights.
- Climate-FEVER (out-of-domain test only): no licence found. It is not redistributed here.
