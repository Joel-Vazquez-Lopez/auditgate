"""Checks the metric and selection helpers of eval/run_grounding.py. Run: .venv/bin/python eval/test_grounding_metrics.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_grounding import bacc, choose_band, choose_t, sentence_spans, chunks  # noqa: E402

assert bacc([1, 0, 1, 0], [1, 0, 0, 0]) == 0.75
assert bacc([1, 1], [1, 0]) == 0.5  # one class only: recall of that class
# Two datasets; t must work for both (mean of per-dataset BAcc).
rows = [("a", 1, 0.9), ("a", 0, 0.2), ("b", 1, 0.6), ("b", 0, 0.4)]
t = choose_t(rows)
assert 0.4 < t <= 0.6, t
lo, hi = choose_band(rows, t, max_review=0.25)
assert lo <= t <= hi
# Same sentence boundaries and char offsets as src/grounding.rs.
text = "Café opens at 9. Ünïcode ✓ works!  Last"
assert [s[0] for s in sentence_spans(text)] == ["Café opens at 9.", "Ünïcode ✓ works!", "Last"]
assert all(text[a:b] == s for s, a, b in sentence_spans(text))
long = " ".join(["word"] * 300)
assert all(len(s.split()) <= 120 for s, _, _ in sentence_spans(long))
doc = " ".join(f"Sentence number {i} has six words." for i in range(40))
c = chunks(doc, 30)
assert all(len(x[0].split()) <= 30 for x in c) and c[-1][2] == len(doc)
assert all(c[i + 1][1] < c[i][2] for i in range(len(c) - 1))
print("ok")
