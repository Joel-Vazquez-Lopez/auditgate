"""Experiment V: verifier comparison on gold evidence, calibration and robustness probes.

    .venv/bin/python eval/eval_verification.py

Temperatures are fitted on `calib`; test-id (SciFact dev), the unrelated-evidence probe and test-ood
(Climate-FEVER) are only scored. Writes results/v1/verification.json and verification.md.
"""
import json

import numpy as np

from common import CLASSES, REGISTRY, RESULTS, VERIFIERS, fit_temperature, load, manifest, metrics, model_revision, softmax, verifier_logits

SETS = {"calib": "scifact_pairs_calib", "test_id": "scifact_pairs_test", "unrelated": "scifact_pairs_test_unrelated",
        "test_ood": "climatefever_pairs"}
data = {k: load(v) for k, v in SETS.items()}
y = {k: np.array([CLASSES.index(p["label"]) for p in v]) for k, v in data.items()}
report = {"manifest": manifest(verifiers={n: {"source": REGISTRY[n]["source"], "revision": model_revision(n)} for n in VERIFIERS}),
          "results": {}}

for name in VERIFIERS:
    logits = {k: verifier_logits(name, v) for k, v in data.items()}
    two_class = np.isinf(logits["calib"][:, 2]).all()
    r = {"two_class_model": bool(two_class)}
    if two_class:
        # Fair comparison on the subset this model can express; NEI pairs are reported separately.
        m = {k: y[k] != 2 for k in data}
        z = {k: np.where(np.isinf(v), -1e9, v) for k, v in logits.items()}
        t = fit_temperature(z["calib"][m["calib"]][:, :2], y["calib"][m["calib"]])
        for k in ("test_id", "test_ood"):
            p = softmax(z[k][m[k]][:, :2], t)
            p3 = np.hstack([p, np.zeros((len(p), 1))])
            r[f"{k}_2class"] = metrics(p3, y[k][m[k]], classes=(0, 1))
        # On unrelated evidence a 2-class model must say supported or contradicted.
        pu = softmax(z["unrelated"][:, :2], t)
        r["unrelated"] = {"pred_contradicted": float((pu.argmax(1) == 1).mean()), "pred_nei": 0.0}
        r["temperature"] = t
    else:
        t = fit_temperature(logits["calib"], y["calib"])
        r["temperature"] = t
        for k in ("calib", "test_id", "test_ood"):
            r[f"{k}_raw"] = metrics(softmax(logits[k]), y[k])
            r[f"{k}_calibrated"] = metrics(softmax(logits[k], t), y[k])
            m = y[k] != 2
            two = softmax(logits[k][m][:, :2])
            r[f"{k}_2class"] = metrics(np.hstack([two, np.zeros((len(two), 1))]), y[k][m], classes=(0, 1))
        pu = softmax(logits["unrelated"], t)
        r["unrelated"] = {"pred_contradicted": float((pu.argmax(1) == 1).mean()),
                          "pred_supported": float((pu.argmax(1) == 0).mean()),
                          "pred_nei": float((pu.argmax(1) == 2).mean()),
                          "p_contradicted_ge_0.9": float((pu[:, 1] >= 0.9).mean())}
    report["results"][name] = r
    print(name, json.dumps({k: (v.get("macro_f1", v) if isinstance(v, dict) else v) for k, v in r.items()}), flush=True)

json.dump(report, open(RESULTS / "verification.json", "w"), indent=2)

rows = ["| Verifier | T | ID acc | ID macro-F1 | ID ECE raw → cal | ID Brier raw → cal | ID 2-class acc | OOD macro-F1 | OOD ECE cal | Unrelated → contradicted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name, r in report["results"].items():
    if r["two_class_model"]:
        rows.append(f"| {name} | {r['temperature']:.2f} | – | – | – | – | {r['test_id_2class']['accuracy']:.3f} | – | – | {r['unrelated']['pred_contradicted']:.3f} |")
    else:
        a, b = r["test_id_raw"], r["test_id_calibrated"]
        rows.append(f"| {name} | {r['temperature']:.2f} | {b['accuracy']:.3f} | {b['macro_f1']:.3f} | {a['ece']:.3f} → {b['ece']:.3f} | "
                    f"{a['brier']:.3f} → {b['brier']:.3f} | {r['test_id_2class']['accuracy']:.3f} | {r['test_ood_calibrated']['macro_f1']:.3f} | "
                    f"{r['test_ood_calibrated']['ece']:.3f} | {r['unrelated']['pred_contradicted']:.3f} |")
(RESULTS / "verification.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
