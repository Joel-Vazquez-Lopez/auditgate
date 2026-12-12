"""Version 2 against version 1 on the held-out sets: paired bootstrap over claims (95% intervals).

    .venv/bin/python eval/compare.py     # reads the cached runs of eval/run_e2e.py; writes results/v1/compare.json
"""
import json

import numpy as np

from common import CACHE, RESULTS, jsonl

OLD, NEW = "lexical_scifact3", "v2_msmarco_generic"
EXPECTED = {"supported": "ALLOW", "contradicted": "BLOCK"}
runs = json.load(open(RESULTS / "e2e.json"))["runs"]


def decisions(name, split):
    """Rows of the cached run whose metrics match the recorded ones (a cache may hold older runs)."""
    for path in sorted(CACHE.glob(f"e2e_{name}_{split}_*.jsonl")):
        rows = jsonl(path)
        d = np.array([r["audit"]["decision"] for r in rows])
        g = np.array([r["gold"] for r in rows])
        if np.isclose(np.mean(d == "REVIEW"), runs[name][split]["review_rate"]):
            return [r["claim_id"] for r in rows], d, g
    raise SystemExit(f"no cached run for {name} {split}")


def measures(d, g, i):
    d, g = d[i], g[i]
    want = np.array([EXPECTED.get(x, "REVIEW") for x in g])
    decided = d != "REVIEW"
    return {"decision_accuracy": np.mean(d == want), "review_rate": np.mean(~decided),
            "false_allow_rate": np.mean((d == "ALLOW") & (g != "supported")),
            "false_block_rate": np.mean((d == "BLOCK") & (g != "contradicted")),
            "wrong_when_decided": np.mean((d != want)[decided])}


out = {}
for split in ("test_id", "test_ood"):
    ids, old, gold = decisions(OLD, split)
    ids2, new, _ = decisions(NEW, split)
    assert ids == ids2
    rng, n = np.random.default_rng(13), len(ids)
    everything = np.arange(n)
    a, b = measures(old, gold, everything), measures(new, gold, everything)
    diffs = []
    for _ in range(5000):
        i = rng.integers(0, n, n)
        x, y = measures(old, gold, i), measures(new, gold, i)
        diffs.append([y[k] - x[k] for k in a])
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    out[split] = {k: {"v1": a[k], "v2": b[k], "difference": b[k] - a[k], "ci95": [lo[j], hi[j]]} for j, k in enumerate(a)}
    print(split, n)
    for k, v in out[split].items():
        print(f"  {k:20} {v['v1']:.3f} -> {v['v2']:.3f}  {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
json.dump(out, open(RESULTS / "compare.json", "w"), indent=2, default=float)
