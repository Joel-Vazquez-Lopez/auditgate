---
license: apache-2.0
base_model: cross-encoder/nli-deberta-v3-base
datasets:
  - allenai/scifact
language:
  - en
pipeline_tag: text-classification
tags:
  - fact-checking
  - scientific-claims
  - nli
---

# AuditGate verifier (version 2)

Decides whether a piece of evidence supports a scientific claim, contradicts it or doesn't settle it. It is the verifier
of [AuditGate](https://github.com/Joel-Vazquez-Lopez/auditgate), which uses it together with retrieval, a calibrated
temperature and decision thresholds. Its scores alone are not decisions.

- Input: evidence as the first text, the claim as the second (cross-encoder, max 256 tokens in training).
- Labels: `contradicted`, `supported`, `insufficient_evidence`.
- Base: `cross-encoder/nli-deberta-v3-base` at revision `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`.

## Training

SciFact claims from the `fit` split (3,670 claim/evidence pairs). The evidence is what AuditGate's search returns at run
time: the closest sentences of the top BM25 documents, including documents that are on topic but don't settle the claim
(labelled `insufficient_evidence`). 3 epochs, learning rate 1e-5, batch 8, seed 13; the epoch with the lowest loss on the
`calib` split (epoch 1 of 3) was kept. Recipe: `eval/train_verifier.py --recipe pipeline` in the repository.

## Results

Inside the complete AuditGate pipeline, with the thresholds chosen on `calib` and fixed before testing:

| Held-out set | Right decision, REVIEW included | Sent to review | Wrong when it decides |
|---|---:|---:|---:|
| SciFact dev (300 claims) | 70.0% | 50.7% | 19.6% |
| Climate-FEVER (1,535 claims, other domain) | 48.3% | 71.7% | 45.2% |

## Limits

Biomedical English. It transfers poorly to other domains. It can decide on documents that are on topic but are not
the annotated evidence. Use it to assist a reviewer, not to replace one.

## Data licence

SciFact claims are CC BY 4.0 and its abstracts (from S2ORC) ODC-By 1.0, per https://github.com/allenai/scifact
(Wadden et al., 2020).
A copy of SciFact on the Hugging Face Hub states CC BY-NC 2.0 instead. Until that is settled, treat these weights
as suitable for non-commercial use only.
