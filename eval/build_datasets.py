"""Builds every evaluation file from the public datasets, deterministically.

    .venv/bin/python eval/build_datasets.py

Inputs:  data/raw/scifact/{corpus,claims_train,claims_dev}.jsonl (SciFact release tarball),
         Climate-FEVER from the Hugging Face Hub (tdiggelm/climate_fever).
Outputs: data/eval/*.jsonl and data/eval/manifest.json (hashes, counts, Climate-FEVER revision).
Splits follow docs/EVALUATION_PROTOCOL.md.
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/scifact"
OUT = ROOT / "data/eval"
OUT.mkdir(parents=True, exist_ok=True)

LABEL = {"SUPPORT": "supported", "CONTRADICT": "contradicted"}
CF_CLAIM = {0: "supported", 1: "contradicted", 2: "insufficient_evidence", 3: "conflicting"}
CF_EVIDENCE = {0: "supported", 1: "contradicted", 2: "insufficient_evidence"}


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def save(name, rows):
    with open(OUT / name, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return name


def sha1_mod5(claim_id):
    return int(hashlib.sha1(claim_id.encode()).hexdigest(), 16) % 5


corpus = {d["doc_id"]: d for d in jsonl(RAW / "corpus.jsonl")}
fit_ids = set(json.load(open(ROOT / "data/tacer/splits/train_claim_ids.json")))
calib_ids = set(json.load(open(ROOT / "data/tacer/splits/validation_claim_ids.json")))


def claim_label(claim):
    labels = {e["label"] for sets in claim.get("evidence", {}).values() for e in sets}
    if not labels:
        return "insufficient_evidence"
    if len(labels) > 1:
        return "conflicting"
    return LABEL[labels.pop()]


def split_of(claim):
    cid = f"scifact:{claim['id']}"
    if cid in fit_ids:
        return "fit"
    if cid in calib_ids:
        return "calib"
    if claim.get("evidence"):
        # Evidence-bearing train claims outside the existing split files: assign by hash.
        return "calib" if sha1_mod5(cid) == 0 else "fit"
    return "calib" if sha1_mod5(cid) == 0 else "fit"


def pairs_for(claim):
    """Verifier pairs: rationale sets with the document label, plus up to two NEI sentences."""
    cid = f"scifact:{claim['id']}"
    rows, rationale = [], {}
    for doc_id, sets in claim.get("evidence", {}).items():
        doc = corpus[int(doc_id)]
        for s in sets:
            rationale.setdefault(int(doc_id), set()).update(s["sentences"])
            premise = " ".join(doc["abstract"][i] for i in sorted(s["sentences"]))
            rows.append({"claim_id": cid, "claim": claim["claim"], "premise": premise, "label": LABEL[s["label"]],
                         "doc_id": f"scifact:{doc_id}", "sentences": sorted(s["sentences"])})
    nei = 0
    for doc_id in claim.get("cited_doc_ids", []):
        doc = corpus.get(int(doc_id))
        if not doc:
            continue
        for i, sentence in enumerate(doc["abstract"]):
            if nei >= 2:
                break
            if i in rationale.get(int(doc_id), set()):
                continue
            rows.append({"claim_id": cid, "claim": claim["claim"], "premise": sentence, "label": "insufficient_evidence",
                         "doc_id": f"scifact:{doc_id}", "sentences": [i]})
            nei += 1
    return rows


def e2e_row(claim):
    return {"claim_id": f"scifact:{claim['id']}", "text": claim["claim"], "gold": claim_label(claim),
            "gold_documents": sorted(f"scifact:{d}" for d in claim.get("evidence", {})),
            "gold_sentences": {f"scifact:{d}": sorted({i for s in sets for i in s["sentences"]})
                               for d, sets in claim.get("evidence", {}).items()}}


manifest = {"files": {}, "counts": {}}

train = jsonl(RAW / "claims_train.jsonl")
dev = jsonl(RAW / "claims_dev.jsonl")
by_split = {"fit": [], "calib": []}
for c in train:
    by_split[split_of(c)].append(c)
by_split["test"] = dev

for split, claims in by_split.items():
    pairs = [p for c in claims for p in pairs_for(c)]
    manifest["files"][f"scifact_pairs_{split}"] = save(f"scifact_pairs_{split}.jsonl", pairs)
    manifest["counts"][f"scifact_pairs_{split}"] = dict(Counter(p["label"] for p in pairs))
    rows = [e2e_row(c) for c in claims]
    manifest["files"][f"scifact_claims_{split}"] = save(f"scifact_claims_{split}.jsonl", rows)
    manifest["counts"][f"scifact_claims_{split}"] = dict(Counter(r["gold"] for r in rows))

# Corpus for the Rust BM25 index: one document per abstract, one passage per sentence.
save("scifact_corpus.jsonl", [{"document_id": f"scifact:{d['doc_id']}", "title": d["title"],
                               "passages": [{"text": s} for s in d["abstract"]]} for d in corpus.values()])
manifest["files"]["scifact_corpus"] = "scifact_corpus.jsonl"

# Robustness: each evidence-bearing test claim paired with the rationale of an unrelated test claim.
rng = random.Random(13)
test_pairs = [p for c in dev for p in pairs_for(c) if p["label"] != "insufficient_evidence"]
shuffled = test_pairs[:]
rng.shuffle(shuffled)
unrelated = []
for a, b in zip(test_pairs, shuffled):
    if a["claim_id"] != b["claim_id"]:
        unrelated.append({**a, "premise": b["premise"], "label": "insufficient_evidence", "doc_id": b["doc_id"],
                          "probe": "unrelated_evidence"})
manifest["files"]["scifact_pairs_test_unrelated"] = save("scifact_pairs_test_unrelated.jsonl", unrelated)

# Climate-FEVER (out of domain).
from datasets import load_dataset  # noqa: E402

cf = load_dataset("tdiggelm/climate_fever")["test"]
manifest["climate_fever_revision"] = getattr(cf, "_fingerprint", None)
cf_pairs, cf_claims, articles = [], [], {}
for row in cf:
    cid = f"climatefever:{row['claim_id']}"
    evs = row["evidences"]
    for e in evs:
        cf_pairs.append({"claim_id": cid, "claim": row["claim"], "premise": e["evidence"],
                         "label": CF_EVIDENCE[e["evidence_label"]], "doc_id": e["article"]})
        sents = articles.setdefault(e["article"], [])
        if e["evidence"] not in sents:
            sents.append(e["evidence"])
    cf_claims.append({"claim_id": cid, "text": row["claim"], "gold": CF_CLAIM[row["claim_label"]],
                      "gold_documents": sorted({e["article"] for e in evs if e["evidence_label"] != 2})})
manifest["files"]["climatefever_pairs"] = save("climatefever_pairs.jsonl", cf_pairs)
manifest["files"]["climatefever_claims"] = save("climatefever_claims.jsonl", cf_claims)
manifest["files"]["climatefever_corpus"] = save(
    "climatefever_corpus.jsonl",
    [{"document_id": a, "title": a, "passages": [{"text": s} for s in sents]} for a, sents in articles.items()])
manifest["counts"]["climatefever_pairs"] = dict(Counter(p["label"] for p in cf_pairs))
manifest["counts"]["climatefever_claims"] = dict(Counter(c["gold"] for c in cf_claims))
manifest["counts"]["climatefever_corpus_documents"] = len(articles)

for key, name in manifest["files"].items():
    manifest.setdefault("sha256", {})[name] = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
json.dump(manifest, open(OUT / "manifest.json", "w"), indent=2)
print(json.dumps(manifest["counts"], indent=1))
