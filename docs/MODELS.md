# Models and data

The registry is `config/models.v1.json`; every Hub model is pinned to a revision. A policy file names the models it uses.

| Registry name | What it does | Source | Licence | Used by the default policy |
|---|---|---|---|---|
| `scifact-pipeline` | Verifier, version 2 | trained here from `nli-generic` | see below | yes |
| `msmarco-minilm` | Ranks evidence sentences | `cross-encoder/ms-marco-MiniLM-L-6-v2` | not confirmed, check its Hub page | yes |
| `scifact-3class` | Verifier, version 1 | trained here from `nli-generic` | see below | no |
| `scifact-pipeline-fact`, `scifact-2class` | Verifiers kept for comparison | trained here | see below | no |
| `nli-generic` | Base model and baseline | `cross-encoder/nli-deberta-v3-base` | Apache-2.0 | no |
| `nli-fact` | Base model and baseline | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | MIT | no |
| `t5-claims` | Claim extraction, `"extraction": "model"` only | `Babelscape/t5-base-summarization-claim-extractor` | **CC BY-NC-SA 4.0, non-commercial** | no |
| `verifiability-distilbert` | Detects opinions, `"extraction": "model"` only | not available: training data missing | – | no |

## Trained weights are not in the repository

`models/` is git-ignored (about 710 MB per model). Without it, the model service answers 503 for these models and no
decision is made. Rebuild the data and the default verifier (about 40 minutes on an Apple M2 with 16 GB):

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

- SciFact (training, calibration, in-domain test): claims CC BY 4.0, abstracts ODC-By 1.0 according to the SciFact
  repository. A copy on the Hugging Face Hub states CC BY-NC 2.0. Settle this before publishing trained weights.
- Climate-FEVER (out-of-domain test only): no licence found. It is not redistributed here.
