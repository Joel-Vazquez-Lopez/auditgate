"""Experiments R (retrieval) and G (relevance gate).

    .venv/bin/python eval/eval_relevance.py

R: gold-document Recall@k of the Rust BM25 index (cached by `auditgate retrieve`).
G: can a gate keep real (often paraphrased) evidence while rejecting unrelated and merely topical
   sentences? Each gate's threshold is chosen on SciFact `calib` for gold-sentence recall >= 0.90, then
   frozen and applied to test-id (SciFact dev) and test-ood (Climate-FEVER).
"""
import json
import random
import re

import numpy as np

from common import CACHE, RESULTS, jsonl, load, manifest, model_revision, softmax, verifier_logits

STOP = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been",
        "being", "with", "by", "from", "as", "that", "this", "these", "those"}


def tokens(text):  # identical to src/overlap.rs::meaningful_tokens
    out = set()
    for t in text.split():
        t = "".join(ch for ch in t if ch.isalnum()).lower()
        if len(t) >= 3 and t not in STOP:
            out.add(t)
    return out


def lexical(claim, sentence):
    c = tokens(claim)
    return len(c & tokens(sentence)) / len(c) if c else 0.0


corpus = {d["document_id"]: d for d in jsonl("data/eval/scifact_corpus.jsonl")}
cf_corpus = {d["document_id"]: d for d in jsonl("data/eval/climatefever_corpus.jsonl")}

# ---------------------------------------------------------------- R: retrieval
retrieval = {}
for name, claims_file, cache_file in [("test_id", "scifact_claims_test", "retrieval_scifact_test.jsonl"),
                                      ("calib", "scifact_claims_calib", "retrieval_scifact_calib.jsonl"),
                                      ("test_ood", "climatefever_claims", "retrieval_climatefever.jsonl")]:
    gold = {c["claim_id"]: set(c["gold_documents"]) for c in load(claims_file)}
    ranked = {r["claim_id"]: [d["document_id"] for d in r["documents"]] for r in jsonl(CACHE / cache_file)}
    ids = [i for i in gold if gold[i]]
    retrieval[name] = {"claims_with_gold_documents": len(ids),
                       **{f"recall@{k}": float(np.mean([bool(gold[i] & set(ranked[i][:k])) for i in ids])) for k in (1, 3, 5, 10, 20)}}
print(json.dumps(retrieval, indent=1))

# ---------------------------------------------------------------- G: relevance pairs
rng = random.Random(7)


def scifact_pairs(split):
    claims = load(f"scifact_claims_{split}")
    ranked = {r["claim_id"]: [d["document_id"] for d in r["documents"]] for r in jsonl(CACHE / f"retrieval_scifact_{split}.jsonl")}
    all_docs = list(corpus)
    rows = []
    for c in claims:
        if not c["gold_documents"]:
            continue
        for doc_id, idxs in c["gold_sentences"].items():
            for i in idxs:
                rows.append((c["text"], corpus[doc_id]["passages"][i]["text"], "gold"))
        distractor_docs = [d for d in ranked[c["claim_id"]][:5] if d not in c["gold_documents"]]
        topical = [p["text"] for d in distractor_docs for p in corpus[d]["passages"]]
        for s in rng.sample(topical, min(5, len(topical))):
            rows.append((c["text"], s, "topical"))
        for _ in range(5):
            d = corpus[rng.choice(all_docs)]
            rows.append((c["text"], rng.choice(d["passages"])["text"], "unrelated"))
    return rows


def climate_pairs():
    pairs = load("climatefever_pairs")
    texts = [p["premise"] for p in pairs]
    rows = []
    for p in pairs:
        kind = "gold" if p["label"] != "insufficient_evidence" else "topical"
        rows.append((p["claim"], p["premise"], kind))
    by_claim = {}
    for p in pairs:
        by_claim.setdefault(p["claim"], p)
    for claim in by_claim:
        for s in rng.sample(texts, 3):
            rows.append((claim, s, "unrelated"))
    return rows


sets = {"calib": scifact_pairs("calib"), "test_id": scifact_pairs("test"), "test_ood": climate_pairs()}


def score(gate, rows):
    if gate == "lexical":
        return np.array([lexical(c, s) for c, s, _ in rows])
    if gate == "msmarco":
        key = CACHE / f"msmarco_{abs(hash(tuple(rows))) % 10**12}.npy"
        if key.exists():
            return np.load(key)
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", revision="233902d25c440f23af6f7d6e94d2946bac0bee0a")
        out = np.array(ce.predict([[c, s] for c, s, _ in rows], batch_size=64))
        np.save(key, out)
        return out
    if gate.startswith("nli:"):
        logits = verifier_logits(gate[4:], [{"claim": c, "premise": s} for c, s, _ in rows])
        return 1.0 - softmax(logits)[:, 2]
    raise ValueError(gate)


def auc(pos, neg):
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


gates = ["lexical", "msmarco", "nli:nli-generic", "nli:scifact-3class"]
report = {"manifest": manifest(models={"msmarco": "cross-encoder/ms-marco-MiniLM-L-6-v2@233902d",
                                       "scifact-3class": model_revision("models/scifact-3class")}),
          "retrieval": retrieval, "pair_counts": {k: {t: sum(r[2] == t for r in v) for t in ("gold", "topical", "unrelated")} for k, v in sets.items()},
          "gates": {}}
for gate in gates:
    s = {k: score(gate, v) for k, v in sets.items()}
    kinds = {k: np.array([r[2] for r in v]) for k, v in sets.items()}
    gold_calib = np.sort(s["calib"][kinds["calib"] == "gold"])
    threshold = float(gold_calib[int(np.floor(0.10 * len(gold_calib)))])  # keeps >= 90% of calib gold sentences
    g = {"threshold": threshold}
    for k in ("calib", "test_id", "test_ood"):
        m = {t: s[k][kinds[k] == t] for t in ("gold", "topical", "unrelated")}
        g[k] = {"gold_recall": float((m["gold"] >= threshold).mean()),
                "topical_accept": float((m["topical"] >= threshold).mean()),
                "unrelated_accept": float((m["unrelated"] >= threshold).mean()),
                "auc_gold_vs_topical": auc(m["gold"], m["topical"]), "auc_gold_vs_unrelated": auc(m["gold"], m["unrelated"])}
    report["gates"][gate] = g
    print(gate, json.dumps(g), flush=True)

json.dump(report, open(RESULTS / "relevance.json", "w"), indent=2)
lines = ["| Gate | Threshold (calib) | ID gold recall | ID topical accept | ID unrelated accept | OOD gold recall | OOD topical accept | OOD unrelated accept | OOD AUC gold/unrelated |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for gate, g in report["gates"].items():
    a, b = g["test_id"], g["test_ood"]
    lines.append(f"| {gate} | {g['threshold']:.3f} | {a['gold_recall']:.3f} | {a['topical_accept']:.3f} | {a['unrelated_accept']:.3f} | "
                 f"{b['gold_recall']:.3f} | {b['topical_accept']:.3f} | {b['unrelated_accept']:.3f} | {b['auc_gold_vs_unrelated']:.3f} |")
(RESULTS / "relevance.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
