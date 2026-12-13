"""Groundedness benchmark on LLM-AggreFact through the Rust pipeline (docs/EVALUATION_PROTOCOL.md, last section).

    cargo build --release
    .venv/bin/uvicorn model_service.app:app --port 8001 &           # one model service for all candidates
    .venv/bin/python eval/run_grounding.py --split dev --per-dataset 600   # all candidates; chooses t and the band
    .venv/bin/python eval/run_grounding.py --split test --candidates <winner> base_chunks   # once, after freezing

Scores are cached per candidate and split in results/grounding/cache/. Results: results/grounding/eval.json.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/groundedness/LLM-AggreFact/data"
OUT = ROOT / "results/grounding"
CACHE = OUT / "cache"
BIN = ROOT / "target/release/auditgate"
SERVICE = "http://127.0.0.1:8001"
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
MAX_SENTENCE_WORDS = 120

CANDIDATES = {
    "generic_chunks": ("grounding-generic", {"method": "chunks", "chunk_words": 350, "max_chunks": 8}),
    "generic_top5": ("grounding-generic", {"method": "top_sentences", "top": 5}),
    "fact_chunks": ("grounding-fact", {"method": "chunks", "chunk_words": 350, "max_chunks": 8}),
    "fact_top5": ("grounding-fact", {"method": "top_sentences", "top": 5}),
    "base_chunks": ("nli-generic", {"method": "chunks", "chunk_words": 350, "max_chunks": 8}),
}
ELIGIBLE = ["generic_chunks", "generic_top5", "fact_chunks", "fact_top5"]


# ---------------------------------------------------------------- metrics and selection

def bacc(labels, preds):
    """Balanced accuracy: mean recall over the classes present in `labels`."""
    labels, preds = np.asarray(labels), np.asarray(preds)
    return float(np.mean([np.mean(preds[labels == c] == c) for c in np.unique(labels)]))


def _by_dataset(rows):
    groups = {}
    for d, y, s in rows:
        groups.setdefault(d, ([], []))
        groups[d][0].append(y)
        groups[d][1].append(s)
    return {d: (np.asarray(y), np.asarray(s)) for d, (y, s) in groups.items()}


def mean_bacc(rows, t):
    return float(np.mean([bacc(y, (s >= t).astype(int)) for y, s in _by_dataset(rows).values()]))


def band_stats(rows, lo, hi):
    """(mean REVIEW share, mean balanced accuracy on decided claims) over datasets."""
    review, decided = [], []
    for y, s in _by_dataset(rows).values():
        keep = (s >= hi) | (s <= lo)
        review.append(1 - keep.mean())
        decided.append(bacc(y[keep], (s[keep] >= hi).astype(int)) if keep.any() else 0.0)
    return float(np.mean(review)), float(np.mean(decided))


def choose_t(rows):
    scores = [(mean_bacc(rows, t), -abs(t - 0.5), t) for t in GRID]
    return float(max(scores)[2])


def choose_band(rows, t, max_review=0.25):
    best = None
    for lo in GRID[GRID <= t]:
        for hi in GRID[GRID >= t]:
            review, decided = band_stats(rows, lo, hi)
            if review > max_review:
                continue
            key = (decided, -review, -(hi - lo))
            if best is None or key > best[0]:
                best = (key, float(lo), float(hi))
    return best[1], best[2]


# ---------------------------------------------------------------- mirror of src/grounding.rs

def sentence_spans(text):
    """(text, start, end) per sentence, char offsets; same rules as grounding::sentence_spans."""
    out, begin = [], 0
    for i, c in enumerate(text):
        end = c in ".!?" and (i + 1 == len(text) or text[i + 1].isspace())
        if end or c == "\n":
            _push(text, begin, i + 1, out)
            begin = i + 1
    _push(text, begin, len(text), out)
    return out


def _push(text, a, b, out):
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    while a < b:
        words, in_word, cut = 0, False, b
        for i in range(a, b):
            if text[i].isspace():
                if in_word and words == MAX_SENTENCE_WORDS:
                    cut = i
                    break
                in_word = False
            elif not in_word:
                in_word, words = True, words + 1
        out.append((text[a:cut], a, cut))
        a = cut
        while a < b and text[a].isspace():
            a += 1


def chunks(text, max_words):
    spans = sentence_spans(text)
    words = [len(s.split()) for s, _, _ in spans]
    out, first = [], 0
    while first < len(spans):
        last, total = first, words[first]
        while last + 1 < len(spans) and total + words[last + 1] <= max_words:
            last += 1
            total += words[last]
        a, b = spans[first][1], spans[last][2]
        out.append((text[a:b], a, b))
        if last + 1 >= len(spans):
            break
        first = last if last > first else last + 1
    return out


def p_supported(row):
    vals = [v for v in row if v is not None]
    m = max(vals)
    e = [np.exp(v - m) if v is not None else 0.0 for v in row]
    return e[0] / sum(e)


SERVICE_MAX_ITEMS = 256  # MAX_ITEMS in model_service/app.py and src/models.rs


def batches(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def python_score(verifier, evidence, doc, claim):
    import urllib.request

    def post(path, body):
        req = urllib.request.Request(SERVICE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def relevance(passages):
        return [x for b in batches(passages, SERVICE_MAX_ITEMS)
                for x in post("/v1/relevance", {"model": "msmarco-minilm", "claim": claim, "passages": b})["scores"]]
    if evidence["method"] == "chunks":
        texts = [c[0] for c in chunks(doc, evidence["chunk_words"])]
        if len(texts) > evidence["max_chunks"]:
            rel = relevance(texts)
            keep = sorted(sorted(range(len(texts)), key=lambda i: -rel[i])[: evidence["max_chunks"]])
            texts = [texts[i] for i in keep]
        logits = post("/v1/verify", {"model": verifier, "claim": claim, "premises": texts})["logits"]
        return max(p_supported(r) for r in logits)
    spans = [s[0] for s in sentence_spans(doc)]
    rel = relevance(spans)
    keep = sorted(sorted(range(len(spans)), key=lambda i: -rel[i])[: evidence["top"]])
    premise = " ".join(spans[i] for i in keep)
    return p_supported(post("/v1/verify", {"model": verifier, "claim": claim, "premises": [premise]})["logits"][0])


# ---------------------------------------------------------------- running

def load_split(split):
    import pandas as pd
    df = pd.read_parquet(next(DATA.glob(f"{split}-*.parquet")))
    return [{"id": f"{split}-{i}", "dataset": r["dataset"], "document": r["doc"], "claim": r["claim"],
             "label": int(r["label"])} for i, r in df.reset_index(drop=True).iterrows()]


def sample_per_dataset(rows, n, seed=13):
    """At most n rows per dataset, drawn with a fixed seed; the original order is kept. n=None keeps every row."""
    if n is None:
        return rows
    rng = np.random.default_rng(seed)
    keep = set()
    for d in sorted({r["dataset"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["dataset"] == d]
        keep.update(idx if len(idx) <= n else rng.choice(idx, n, replace=False).tolist())
    return [r for i, r in enumerate(rows) if i in keep]


def policy_file(name):
    verifier, evidence = CANDIDATES[name]
    path = CACHE / f"policy_{name}.json"
    path.write_text(json.dumps({"version": f"grounding-eval+{name}", "verifier": verifier, "evidence": evidence,
                                "t": 0.5, "t_low": 0.5, "t_high": 0.5}))
    return path


def rust_scores(name, split, rows):
    out = CACHE / f"scores_{name}_{split}.jsonl"
    if not out.exists():
        pairs = CACHE / f"pairs_{split}.jsonl"
        pairs.write_text("".join(json.dumps({k: r[k] for k in ("id", "document", "claim")}) + "\n" for r in rows))
        start = time.time()
        tmp = out.with_suffix(".partial")
        subprocess.run([str(BIN), "check-claims", "--grounding-policy", str(policy_file(name)), "--input", str(pairs),
                        "--output", str(tmp)], check=True)
        tmp.rename(out)
        print(f"  {name} {split}: {time.time() - start:.0f}s", flush=True)
    return {r["id"]: r["score"] for r in map(json.loads, out.read_text().splitlines())}


def summary(rows, t, lo, hi):
    per = {}
    for d, (y, s) in sorted(_by_dataset(rows).items()):
        keep = (s >= hi) | (s <= lo)
        per[d] = {"n": int(len(y)), "bacc": round(100 * bacc(y, (s >= t).astype(int)), 1),
                  "review": round(float(1 - keep.mean()), 3),
                  "decided_bacc": round(100 * bacc(y[keep], (s[keep] >= hi).astype(int)), 1) if keep.any() else None}
    review, decided = band_stats(rows, lo, hi)
    return {"t": t, "t_low": lo, "t_high": hi, "mean_bacc": round(100 * mean_bacc(rows, t), 1),
            "mean_review": round(review, 3), "mean_decided_bacc": round(100 * decided, 1), "datasets": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--mirror", type=int, default=200)
    ap.add_argument("--per-dataset", type=int, default=None,
                    help="dev only: score a fixed sample of at most this many rows per dataset (protocol amendment)")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "eval.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    if args.split == "test":
        policy = json.loads((ROOT / "config/policy.grounding.v1.json").read_text())
        protocol = (ROOT / "docs/EVALUATION_PROTOCOL.md").read_text()
        if policy["version"].endswith("-draft") or "Groundedness winner" not in protocol:
            raise SystemExit("Freeze the winner first: non-draft config/policy.grounding.v1.json and its line in "
                             "docs/EVALUATION_PROTOCOL.md.")

    if args.split == "test" and args.per_dataset is not None:
        raise SystemExit("The test split is always scored in full.")
    rows = sample_per_dataset(load_split(args.split), args.per_dataset)
    tag = args.split if args.per_dataset is None else f"{args.split}-s{args.per_dataset}"
    for name in args.candidates:
        scores = rust_scores(name, tag, rows)
        triples = [(r["dataset"], r["label"], scores[r["id"]]) for r in rows]
        entry = results.setdefault(name, {})
        if args.split == "dev":
            t = choose_t(triples)
            lo, hi = choose_band(triples, t)
        else:
            t, lo, hi = (entry["dev"][k] for k in ("t", "t_low", "t_high"))
        entry[args.split] = summary(triples, t, lo, hi)
        entry[args.split]["rows"] = len(rows)
        if args.per_dataset is not None:
            entry[args.split]["per_dataset_sample"] = {"max_rows": args.per_dataset, "seed": 13}
        if args.split == "dev" and args.mirror:
            sample = rows[:: max(1, len(rows) // args.mirror)][: args.mirror]
            verifier, evidence = CANDIDATES[name]
            diffs = [abs(python_score(verifier, evidence, r["document"], r["claim"]) - scores[r["id"]]) for r in sample]
            entry["mirror"] = {"rows": len(sample), "max_abs_diff": max(diffs),
                               "mismatches": int(sum(d >= 1e-4 for d in diffs))}
        print(name, args.split, {k: entry[args.split][k] for k in ("t", "t_low", "t_high", "mean_bacc", "mean_review",
                                                                    "mean_decided_bacc")}, entry.get("mirror"), flush=True)
        results_path.write_text(json.dumps(results, indent=2))
    if args.split == "dev":
        eligible = [n for n in ELIGIBLE if n in results and "dev" in results[n]]
        if eligible:
            print("best on dev:", max(eligible, key=lambda n: (results[n]["dev"]["mean_bacc"], -ELIGIBLE.index(n))))


if __name__ == "__main__":
    main()
