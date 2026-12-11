"""V0.1 end-to-end check: runs the release binary on examples/cases.json against
examples/corpus.jsonl and compares each overall decision with the expected one.

Requires the model service on 127.0.0.1:8001:
    .venv/bin/uvicorn model_service.app:app --port 8001
    cargo build --release && .venv/bin/python scripts/check_v0_1.py

Writes the full structured outputs to results/v0_1/cases.json. Exit code 1 if any case differs.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "target" / "release" / "auditgate"
CORPUS = ROOT / "examples" / "corpus.jsonl"

cases = json.loads((ROOT / "examples" / "cases.json").read_text())
outputs, failures = [], 0
for case in cases:
    start = time.perf_counter()
    run = subprocess.run([str(BINARY), "--corpus", str(CORPUS), case["text"]], capture_output=True, text=True)
    seconds = time.perf_counter() - start
    if run.returncode != 0:
        print(f"FAIL {case['name']}: exit {run.returncode}: {run.stderr.strip()}")
        failures += 1
        continue
    result = json.loads(run.stdout)
    ok = result["decision"] == case["expected"]
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'} {case['name']}: expected {case['expected']}, got {result['decision']} ({seconds:.1f}s)")
    for claim in result["claims"]:
        top = claim["evidence"][0] if claim["evidence"] else None
        evidence = f"{top['source_url']}: {top['verification_label']} {top['verification_confidence']:.3f}" if top else "no evidence"
        print(f"    claim: {claim['claim']!r} -> {claim['decision']} [{evidence}]")
    outputs.append({"case": case, "seconds": round(seconds, 2), "result": result})

(ROOT / "results" / "v0_1").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "v0_1" / "cases.json").write_text(json.dumps(outputs, indent=2) + "\n")
print(f"{len(cases) - failures}/{len(cases)} cases match")
sys.exit(1 if failures else 0)
