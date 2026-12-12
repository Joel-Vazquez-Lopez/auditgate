"""Verifier training pairs that look like what the pipeline really verifies.

    .venv/bin/python eval/premises.py     # needs results/v1/cache/retrieval_scifact_{fit,calib}.jsonl

At run time the premise is the top 3 sentences of a BM25 result, not a hand-picked rationale. For each claim:
- gold document, a complete rationale set among the selected sentences -> the document's label ("evidence");
- gold document, no complete rationale selected -> excluded, its correct label is unclear;
- up to MAX_DISTRACTORS other documents from the BM25 top 5 -> insufficient_evidence ("distractor").
SciFact is not exhaustively annotated, so a few distractors may be real evidence (label noise).
Only `fit` and `calib` exist here; held-out splits are never read.
"""
import json
from collections import Counter

from common import CACHE, DATA, jsonl

TOP_DOCUMENTS, MAX_SENTENCES, MAX_DISTRACTORS = 5, 3, 2
LABEL = {"SUPPORT": "supported", "CONTRADICT": "contradicted"}
STOP = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been",
        "being", "with", "by", "from", "as", "that", "this", "these", "those"}


def tokens(text):
    """Mirror of src/overlap.rs::meaningful_tokens."""
    words = ("".join(ch for ch in t if ch.isalnum()).lower() for t in text.split())
    return {w for w in words if len(w.encode()) >= 3 and w not in STOP}


def select(claim, sentences, k=MAX_SENTENCES):
    """Indices of the k sentences covering most claim words (ties: earlier first), in document order."""
    c = tokens(claim)
    ranked = sorted(range(len(sentences)), key=lambda i: -(len(c & tokens(sentences[i])) / len(c) if c else 0.0))
    return sorted(ranked[:k])


def pairs_for(claim, ranked_docs, corpus):
    rows = []

    def add(doc_id, idxs, label, kind):
        rows.append({"claim_id": f"scifact:{claim['id']}", "claim": claim["claim"],
                     "premise": " ".join(corpus[doc_id][i] for i in idxs), "label": label,
                     "doc_id": doc_id, "sentences": idxs, "kind": kind})

    gold = {f"scifact:{d}": sets for d, sets in claim.get("evidence", {}).items()}
    for doc_id, sets in gold.items():
        idxs = select(claim["claim"], corpus[doc_id])
        if any(set(s["sentences"]) <= set(idxs) for s in sets):
            add(doc_id, idxs, LABEL[sets[0]["label"]], "evidence")
    for doc_id in [d for d in ranked_docs[:TOP_DOCUMENTS] if d not in gold][:MAX_DISTRACTORS]:
        add(doc_id, select(claim["claim"], corpus[doc_id]), "insufficient_evidence", "distractor")
    return rows


def build(split):
    assert split in ("fit", "calib"), "held-out data is never used for training or selection"
    corpus = {d["document_id"]: [p["text"] for p in d["passages"]] for d in jsonl(DATA / "scifact_corpus.jsonl")}
    ids = {c["claim_id"] for c in jsonl(DATA / f"scifact_claims_{split}.jsonl")}
    ranked = {r["claim_id"]: [d["document_id"] for d in r["documents"]]
              for r in jsonl(CACHE / f"retrieval_scifact_{split}.jsonl")}
    claims = [c for c in jsonl(DATA.parent / "raw/scifact/claims_train.jsonl") if f"scifact:{c['id']}" in ids]
    assert len(claims) == len(ids)
    return [p for c in claims for p in pairs_for(c, ranked[f"scifact:{c['id']}"], corpus)]


if __name__ == "__main__":
    for split in ("fit", "calib"):
        rows = build(split)
        with open(DATA / f"scifact_pipeline_pairs_{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(split, len(rows), dict(Counter((r["kind"], r["label"]) for r in rows)))
