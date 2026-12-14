---
license: mit
base_model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
datasets:
  - lytang/C2D-and-D2C-MiniCheck
language:
  - en
pipeline_tag: text-classification
tags:
  - groundedness
  - hallucination-detection
  - fact-checking
  - nli
---

# AuditGate groundedness verifier

Says whether a sentence is supported by a passage of text. It is the verifier behind
[AuditGate](https://github.com/Joel-Vazquez-Lopez/auditgate)'s answer checker, which splits an AI answer into sentences,
picks the closest passages of the source documents and applies decision thresholds. Its scores alone are not decisions.

- Input: the passage as the first text, the sentence as the second (cross-encoder, up to 512 tokens).
- Score: p(supported) = softmax(logits)[`supported`]. The other two labels (`contradicted`, `insufficient_evidence`)
  both mean "not supported"; the training data doesn't tell them apart.
- Base: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` at revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` (0.18B).

**Try it:** [Colab notebook](https://colab.research.google.com/github/Joel-Vazquez-Lopez/auditgate/blob/main/notebooks/try_auditgate.ipynb) with the full pipeline (passages, ranking, thresholds), free on CPU.

## Training

MiniCheck's synthetic C2D and D2C data (14,395 pairs, MIT; Tang et al., 2024), 5% held out with seed 13. Binary
cross-entropy on p(supported), learning rate 1e-5, effective batch 8, max length 512, 3 epochs; the epoch with the lowest
held-out loss was kept (epoch 2: 0.380). Recipe: `eval/train_grounding.py --base nli-fact` in the repository.

## Results

On LLM-AggreFact's test split (11 datasets, 29,320 claims), inside AuditGate's pipeline (passages of 350 words, the 8
closest kept, highest score wins) with a threshold of 0.78 chosen on dev: **mean balanced accuracy 71.9**. For
comparison on the leaderboard on 2026-12-14: AlignScore 70.5, MiniCheck-DeBERTa-L 73.1, MiniCheck-Flan-T5-L 75.0.
Per-dataset scores and the protocol are in the repository.

## Limits

English. Weak on news summaries (CNN 59.5) and answers to expert questions (ExpertQA 58.1). It can be confidently wrong
on paraphrased changes of detail, for example a changed time limit worded differently from the source.
