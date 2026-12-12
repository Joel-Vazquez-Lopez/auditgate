"""Run: .venv/bin/python eval/test_premises.py   (the parity check needs a cached calib run of run_e2e.py)"""
from common import CACHE, DATA, jsonl
from premises import build, pairs_for, select


def test_labels():
    corpus = {"scifact:1": ["zinc helps mice", "unrelated", "other", "nothing", "zinc mice cells"],
              "scifact:2": ["zinc story"], "scifact:3": ["mice story"], "scifact:4": ["more mice"]}
    claim = {"id": 9, "claim": "zinc helps mice", "evidence": {"1": [{"sentences": [0], "label": "CONTRADICT"}]}}
    rows = pairs_for(claim, ["scifact:2", "scifact:1", "scifact:3", "scifact:4"], corpus)
    assert [(r["doc_id"], r["label"]) for r in rows] == [
        ("scifact:1", "contradicted"), ("scifact:2", "insufficient_evidence"), ("scifact:3", "insufficient_evidence")]
    claim["evidence"]["1"][0]["sentences"] = [3]  # rationale not selected: no reliable label, so no pair
    assert all(r["doc_id"] != "scifact:1" for r in pairs_for(claim, ["scifact:1"], corpus))


def test_selection_matches_rust():
    corpus = {d["document_id"]: [p["text"] for p in d["passages"]] for d in jsonl(DATA / "scifact_corpus.jsonl")}
    path = next(CACHE.glob("e2e_lexical_scifact3_calib_*.jsonl"))
    checked = 0
    for row in jsonl(path):
        for e in row["audit"]["evidence"]:
            assert [s["index"] for s in e["sentences"]] == select(row["audit"]["claim"], corpus[e["document_id"]])
            checked += 1
    assert checked > 700, checked
    print("rust parity on", checked, "documents")


def test_no_held_out_claims():
    held_out = {c["claim_id"] for c in jsonl(DATA / "scifact_claims_test.jsonl")}
    fit, calib = ({r["claim_id"] for r in build(s)} for s in ("fit", "calib"))
    assert not fit & calib and not (fit | calib) & held_out


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
