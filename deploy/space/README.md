---
title: AuditGate
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: docker
app_port: 3000
license: mit
short_description: Checks whether an AI answer is backed by its documents
models:
  - Jovaz/auditgate-groundedness
  - Jovaz/auditgate-verifier
  - cross-encoder/ms-marco-MiniLM-L6-v2
---

# AuditGate

Paste the documents an AI assistant was given and the answer it wrote. AuditGate checks each sentence of the answer
against the documents and marks it **backed**, **not supported** or **unsure, a person should look**, showing the
passage it was checked against.

A second tab checks scientific claims against 5,183 biomedical research abstracts and decides **ALLOW**, **BLOCK** or
**REVIEW** for each.

Source, evaluation protocol and results: https://github.com/Joel-Vazquez-Lopez/auditgate

## Before you trust it

- Answer checking scores 71.9 (mean balanced accuracy) on the LLM-AggreFact benchmark: better than AlignScore, a little
  below MiniCheck's 0.4B models. It makes mistakes, some confident; about a quarter of sentences are marked unsure.
- Science claims: on held-out claims, 70% of decisions are right (REVIEW included) and about 1 in 5 automatic decisions
  is wrong; outside biomedical topics almost half are.
- English only. Opinions and questions are checked as if they were facts.

## This demo

- Each visitor can run 20 checks an hour; everybody together, 300. Two checks run at a time.
- Submitted text is not stored. A record of each decision is kept without the text, and is lost when the Space restarts.
- Web search is off.

## Credits and licences

- Code: MIT.
- Evidence: the SciFact corpus (Wadden et al., 2020, "Fact or Fiction: Verifying Scientific Claims"). Abstracts from
  S2ORC, ODC-By 1.0; claims CC BY 4.0. https://github.com/allenai/scifact
- Answer verifier: [Jovaz/auditgate-groundedness](https://huggingface.co/Jovaz/auditgate-groundedness), fine-tuned from
  `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT) on MiniCheck's training data (MIT).
- Science verifier: [Jovaz/auditgate-verifier](https://huggingface.co/Jovaz/auditgate-verifier), fine-tuned from
  `cross-encoder/nli-deberta-v3-base` (Apache 2.0).
- Sentence ranking: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache 2.0).
