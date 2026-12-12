"""Experiment E: the complete Rust pipeline, end to end.

    .venv/bin/uvicorn model_service.app:app --port 8001 &   # model service
    cargo build --release
    .venv/bin/python eval/run_e2e.py --configs msmarco_scifact3 baseline_v01 --sets        # calib only
    .venv/bin/python eval/run_e2e.py --configs msmarco_scifact3 baseline_v01 --sets test_id test_ood

For each configuration: run `auditgate audit-claims` on SciFact calib, choose decision thresholds there
(smallest review rate with false-allow <= 5% and false-block <= 5%), freeze the policy file, then run it
once on each held-out set. Metrics use the decisions made by Rust; a Python mirror of policy::decide is
only used for risk-coverage curves and is checked against Rust on every claim.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from common import CACHE, CLASSES, RESULTS, fit_temperature, load, manifest, model_revision, verifier_logits

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target/release/auditgate"
POLICIES = RESULTS / "policies"
SETS = {"calib": ("data/eval/scifact_claims_calib.jsonl", "data/eval/scifact_corpus.jsonl"),
        "test_id": ("data/eval/scifact_claims_test.jsonl", "data/eval/scifact_corpus.jsonl"),
        "test_ood": ("data/eval/climatefever_claims.jsonl", "data/eval/climatefever_corpus.jsonl")}
GOLD_DOCS = {c["claim_id"]: c["gold_documents"] for path, _ in SETS.values() for c in map(json.loads, open(ROOT / path))}
EXPECTED = {"supported": "ALLOW", "contradicted": "BLOCK", "insufficient_evidence": "REVIEW", "conflicting": "REVIEW"}

rel = json.load(open(RESULTS / "relevance.json"))["gates"]
ver = json.load(open(RESULTS / "verification.json"))["results"]


# Version 2 candidates (docs/EVALUATION_PROTOCOL.md): verifier base x relevance, and the extra selection guard.
V2 = {"v2_lexical_generic": ("lexical", "scifact-pipeline"), "v2_msmarco_generic": ("msmarco", "scifact-pipeline"),
      "v2_lexical_fact": ("lexical", "scifact-pipeline-fact"), "v2_msmarco_fact": ("msmarco", "scifact-pipeline-fact")}
V2_MAX_INSUFFICIENT_BLOCKED = 4


def pipeline_temperature(verifier):
    """Temperature fitted on the `calib` pipeline pairs (logits are cached, so it is stable between runs)."""
    pairs = load("scifact_pipeline_pairs_calib")
    return fit_temperature(verifier_logits(verifier, pairs), np.array([CLASSES.index(p["label"]) for p in pairs]))


def config(name):
    """Configuration -> policy dict (decision thresholds filled in by selection unless fixed)."""
    gate = {"lexical": ("lexical", "msmarco-minilm", rel["lexical"]["threshold"]),
            "msmarco": ("model", "msmarco-minilm", rel["msmarco"]["threshold"]),
            "nli": ("model", "scifact-3class", rel["nli:scifact-3class"]["threshold"])}
    if name in V2:
        relevance, verifier = V2[name]
        c = dict(gate=gate[relevance], verifier=verifier, T=pipeline_temperature(verifier))
    else:
        c = {
            "baseline_v01": dict(gate=("lexical", "msmarco-minilm", 0.5), verifier="nli-generic", T=1.0, docs=3, sents=1, fixed=(0.9, 0.9)),
            "lexical_scifact3": dict(gate=gate["lexical"], verifier="scifact-3class", T=ver["scifact-3class"]["temperature"]),
            "msmarco_scifact3": dict(gate=gate["msmarco"], verifier="scifact-3class", T=ver["scifact-3class"]["temperature"]),
            "nli_scifact3": dict(gate=gate["nli"], verifier="scifact-3class", T=ver["scifact-3class"]["temperature"]),
            "msmarco_generic": dict(gate=gate["msmarco"], verifier="nli-generic", T=ver["nli-generic"]["temperature"]),
            "msmarco_scifact2": dict(gate=gate["msmarco"], verifier="scifact-2class", T=ver["scifact-2class"]["temperature"]),
        }[name]
    method, model, threshold = c["gate"]
    return {
        "version": f"policy-v{2 if name in V2 else 1}.0+{name}",
        "extraction": "sentences",
        "retrieval": {"top_documents": c.get("docs", 5)},
        "relevance": {"method": method, "model": model, "threshold": threshold, "max_sentences_per_document": c.get("sents", 3)},
        "verification": {"model": c["verifier"], "temperature": c["T"]},
        "decision": {"support_threshold": (c.get("fixed") or (0.9, 0.9))[0], "contradiction_threshold": (c.get("fixed") or (0.9, 0.9))[1]},
        "notes": "",
    }, bool(c.get("fixed"))


def run(policy_path, split, name):
    """Runs the Rust engine; cached per policy content, model weights and split."""
    policy = json.loads(policy_path.read_text())
    policy.pop("notes")
    models = [model_revision(policy["verification"]["model"]), model_revision(policy["relevance"]["model"])]
    key = hashlib.sha256(json.dumps([policy, models], sort_keys=True).encode()).hexdigest()[:12]
    out = CACHE / f"e2e_{name}_{split}_{key}.jsonl"
    partial = out.with_suffix(".partial")  # renamed only when the run completes
    if out.exists():
        return [json.loads(l) for l in open(out)]
    claims, corpus = SETS[split]
    start = time.time()
    subprocess.run([str(BIN), "audit-claims", "--policy", str(policy_path), "--corpus", str(ROOT / corpus),
                    "--input", str(ROOT / claims), "--output", str(partial)], check=True)
    partial.rename(out)
    print(f"  {split}: {time.time() - start:.0f}s", flush=True)
    return [json.loads(l) for l in open(out)]


def softmax(z, t):
    z = np.array([x if x is not None else -np.inf for x in z], dtype=float) / t
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def mirror(row, policy, s=None, c=None):
    """Python copy of policy::decide on the stored logits."""
    s = policy["decision"]["support_threshold"] if s is None else s
    c = policy["decision"]["contradiction_threshold"] if c is None else c
    probs = [softmax(e["logits"], policy["verification"]["temperature"]) for e in row["audit"]["evidence"]]
    if not probs:
        return "REVIEW"
    sup, con = max(p[0] for p in probs) >= s, max(p[1] for p in probs) >= c
    return "REVIEW" if sup == con else ("ALLOW" if sup else "BLOCK")


def distractors_only(rows, policy):
    """Robustness: the decision when no gold document is retrieved. Documents are verified independently, so
    dropping the gold documents' evidence replays the rule on the remaining ones. REVIEW is the only correct
    answer (caveat: an unannotated document can still be real evidence)."""
    decisions = []
    for r in rows:
        gold = set(GOLD_DOCS.get(r["claim_id"], []))
        if gold:
            evidence = [e for e in r["audit"]["evidence"] if e["document_id"] not in gold]
            decisions.append(mirror({"audit": {"evidence": evidence}}, policy))
    return {"n": len(decisions), **{d: decisions.count(d) / len(decisions) for d in ("ALLOW", "REVIEW", "BLOCK")}}


def service_memory():
    """Peak since the service started: restart it before each configuration to compare configurations."""
    with urllib.request.urlopen(os.environ.get("AUDITGATE_MODEL_SERVICE", "http://127.0.0.1:8001") + "/health", timeout=10) as r:
        return json.load(r)["memory"]


def score(decisions, gold):
    d, g = np.array(decisions), np.array(gold)
    n = len(d)
    committed = d != "REVIEW"
    correct = np.array([EXPECTED[x] == y for x, y in zip(g, d)])
    out = {"n": n, "decision_accuracy": float(correct.mean()),
           "false_allow_rate": float(np.mean((d == "ALLOW") & (g != "supported"))),
           "false_block_rate": float(np.mean((d == "BLOCK") & (g != "contradicted"))),
           # The same errors as a share of the claims where that error is possible.
           "false_allow_given_not_supported": float(np.mean(d[g != "supported"] == "ALLOW")),
           "false_block_given_not_contradicted": float(np.mean(d[g != "contradicted"] == "BLOCK")),
           "insufficient_blocked": float(np.mean(d[g == "insufficient_evidence"] == "BLOCK")) if (g == "insufficient_evidence").any() else None,
           "review_rate": float(np.mean(~committed)), "coverage": float(np.mean(committed)),
           "risk_on_committed": float(np.mean(~correct[committed])) if committed.any() else None,
           "by_gold": {lab: {dec: int(np.sum((g == lab) & (d == dec))) for dec in ("ALLOW", "REVIEW", "BLOCK")} for lab in sorted(set(g))}}
    return out


def select(rows, policy, max_insufficient_blocked=None):
    gold = [r["gold"] for r in rows]
    best = None
    grid = np.round(np.arange(0.51, 0.995, 0.01), 2)
    for s in grid:
        for c in grid:
            m = score([mirror(r, policy, s, c) for r in rows], gold)
            guard = max_insufficient_blocked is None or m["by_gold"]["insufficient_evidence"]["BLOCK"] <= max_insufficient_blocked
            if m["false_allow_rate"] <= 0.05 and m["false_block_rate"] <= 0.05 and guard:
                key = (m["review_rate"], -s - c)
                if best is None or key < best[0]:
                    best = (key, float(s), float(c), m)
    if best is None:
        return 0.99, 0.99, False
    return best[1], best[2], True


def curve(rows, policy):
    gold = [r["gold"] for r in rows]
    pts = []
    for t in np.round(np.arange(0.52, 1.0, 0.02), 2):
        m = score([mirror(r, policy, t, t) for r in rows], gold)
        pts.append({"threshold": float(t), "coverage": m["coverage"], "risk": m["risk_on_committed"],
                    "false_allow": m["false_allow_rate"], "false_block": m["false_block_rate"]})
    return pts


ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", required=True)
ap.add_argument("--sets", nargs="*", default=["test_id"])
args = ap.parse_args()
POLICIES.mkdir(parents=True, exist_ok=True)
summary_path = RESULTS / "e2e.json"
summary = json.load(open(summary_path)) if summary_path.exists() else {"runs": {}}

for name in args.configs:
    print(name, flush=True)
    policy, fixed = config(name)
    draft = POLICIES / f"{name}.draft.json"
    draft.write_text(json.dumps(policy, indent=2))
    calib_rows = run(draft, "calib", name)
    if fixed:
        met = True
    else:
        s, c, met = select(calib_rows, policy, V2_MAX_INSUFFICIENT_BLOCKED if name in V2 else None)
        policy["decision"] = {"support_threshold": s, "contradiction_threshold": c}
    policy["notes"] = ("Fixed V0.1 thresholds." if fixed else
                       f"Thresholds selected on SciFact calib ({len(calib_rows)} claims): min review rate s.t. false-allow <= 5% and false-block <= 5%"
                       + (f" and at most {V2_MAX_INSUFFICIENT_BLOCKED} insufficient-evidence claims blocked" if name in V2 else "")
                       + ("" if met else " (target not reachable: most conservative thresholds used)") + ".")
    frozen = POLICIES / f"{name}.json"
    frozen.write_text(json.dumps(policy, indent=2) + "\n")
    entry = {"policy": policy, "target_met_on_calib": met,
             "calib": score([mirror(r, policy) for r in calib_rows], [r["gold"] for r in calib_rows])}
    c = entry["calib"]
    print(f"  calib: thresholds {policy['decision']} met={met} acc {c['decision_accuracy']:.3f} FA {c['false_allow_rate']:.3f} "
          f"FB {c['false_block_rate']:.3f} review {c['review_rate']:.3f}", flush=True)
    for split in args.sets:
        rows = run(frozen, split, name)
        rust = [r["audit"]["decision"] for r in rows]
        mismatches = sum(a != mirror(r, policy) for a, r in zip(rust, rows))
        lat = np.array([r["timings"]["total_ms"] for r in rows])
        entry[split] = {**score(rust, [r["gold"] for r in rows]), "python_mirror_mismatches": mismatches,
                        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean())},
                        "distractors_only": distractors_only(rows, policy),
                        "service_memory": service_memory(),
                        "curve": curve(rows, policy)}
        e = entry[split]
        print(f"  {split}: acc {e['decision_accuracy']:.3f} FA {e['false_allow_rate']:.3f} FB {e['false_block_rate']:.3f} "
              f"review {e['review_rate']:.3f} NEI->BLOCK {e['insufficient_blocked']} mirror-mismatch {mismatches}", flush=True)
    summary["runs"][name] = entry
    summary["manifest"] = manifest()
    json.dump(summary, open(summary_path, "w"), indent=2)
