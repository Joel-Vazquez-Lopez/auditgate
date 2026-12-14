"""Run: .venv/bin/python model_service/test_truncation.py  (uses the cached nli-generic tokenizer)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transformers import AutoTokenizer  # noqa: E402

from model_service.app import encode_pairs, hub_kwargs, resolve  # noqa: E402

entry = resolve("nli-generic")
tok = AutoTokenizer.from_pretrained(entry["path"], **hub_kwargs(entry))
doc = "The handbook gives staff twenty days of paid leave each year. " * 60
short = "Staff get twenty days of paid leave."
long_claim = " ".join(["The policy also covers every contractor and visitor on site"] * 40)

# Ordinary pairs: exactly what tokenizer(..., truncation="only_first") gives.
plain = tok([doc, doc], [short, short], truncation="only_first", max_length=256, padding=True, return_tensors="pt")
mine = encode_pairs(tok, [doc, doc], [short, short], 256)
assert (plain["input_ids"] == mine["input_ids"]).all()

# A claim longer than max_length no longer raises; the pair is cut to fit, and the ordinary pair beside it
# keeps the tokens it would have had on its own.
mixed = encode_pairs(tok, [doc, doc], [short, long_claim], 256)
assert mixed["input_ids"].shape[1] <= 256
alone = tok([doc], [short], truncation="only_first", max_length=256, return_tensors="pt")["input_ids"][0]
assert (mixed["input_ids"][0][: len(alone)] == alone).all()
print("ok")
