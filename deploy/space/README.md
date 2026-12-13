---
title: AuditGate
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: docker
app_port: 3000
license: mit
short_description: Checks scientific claims against 5,183 research abstracts
models:
  - Jovaz/auditgate-verifier
  - cross-encoder/ms-marco-MiniLM-L6-v2
---

# AuditGate

Paste a text. AuditGate splits it into claims, looks for evidence among 5,183 biomedical research abstracts and decides
for each claim: **ALLOW** (the evidence supports it), **BLOCK** (the evidence contradicts it) or **REVIEW** (the evidence
doesn't settle it, so a person should look). Every decision shows the sentences behind it.

Source, evaluation protocol and results: https://github.com/Joel-Vazquez-Lopez/auditgate

## Before you trust it

- It assists a reviewer; it doesn't replace one. On held-out scientific claims, 70% of decisions are right (REVIEW
  included) and about 1 in 5 automatic decisions is wrong.
- It only knows these abstracts. Outside biomedical topics most claims end in REVIEW, and almost half of its automatic
  decisions there are wrong.
- English only. Opinions and questions are checked as if they were facts.

## This demo

- Each visitor can run 20 checks an hour; everybody together, 300. Two checks run at a time.
- Submitted text is not stored. A record of each decision is kept without the text, and is lost when the Space restarts.
- Web search is off.

## Credits and licences

- Code: MIT.
- Evidence: the SciFact corpus (Wadden et al., 2020, "Fact or Fiction: Verifying Scientific Claims"). Abstracts from
  S2ORC, ODC-By 1.0; claims CC BY 4.0. https://github.com/allenai/scifact
- Verifier: [Jovaz/auditgate-verifier](https://huggingface.co/Jovaz/auditgate-verifier), fine-tuned from
  `cross-encoder/nli-deberta-v3-base` (Apache 2.0).
- Sentence ranking: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache 2.0).
