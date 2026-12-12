"""Fine-tunes the SciFact verifier on the `fit` split only.

    .venv/bin/python eval/train_verifier.py --recipe 3class   # keeps the NLI head (supported/contradicted/NEI)
    .venv/bin/python eval/train_verifier.py --recipe pipeline # same head; adds run-time-like premises (eval/premises.py)
    .venv/bin/python eval/train_verifier.py --recipe pipeline --base nli-fact   # -> models/scifact-pipeline-fact
    .venv/bin/python eval/train_verifier.py --recipe 2class   # reproduces the earlier recipe (new 2-class head)

All start from cross-encoder/nli-deberta-v3-base unless --base says otherwise. Seeded; writes models/scifact-<recipe>/
and results/v1/train_<recipe>.json. Model selection uses `calib` loss only.
"""
import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import ALIASES, DEVICE, MODELS, RESULTS, load, manifest, model_source

ap = argparse.ArgumentParser()
ap.add_argument("--recipe", choices=["2class", "3class", "pipeline"], required=True)
ap.add_argument("--base", choices=["nli-generic", "nli-fact"], default="nli-generic")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accumulate", type=int, default=2)
ap.add_argument("--max-length", type=int, default=256)
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()
BASE, pinned = model_source(args.base)
name = args.recipe + ("-fact" if args.base == "nli-fact" else "")
torch.manual_seed(args.seed)
np.random.seed(args.seed)

fit, calib = load("scifact_pairs_fit"), load("scifact_pairs_calib")
if args.recipe == "pipeline":
    # Clean rationales plus what the pipeline really verifies; early stopping on the latter only.
    fit, calib = fit + load("scifact_pipeline_pairs_fit"), load("scifact_pipeline_pairs_calib")
if args.recipe == "2class":
    # Earlier recipe: SUPPORT/CONTRADICT only, freshly initialised 2-class head.
    labels = ["supported", "contradicted"]
    fit = [p for p in fit if p["label"] in labels]
    calib = [p for p in calib if p["label"] in labels]
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2, ignore_mismatched_sizes=True, **pinned)
else:
    # Keep the pretrained 3-way NLI head; just rename its labels (contradiction/entailment/neutral).
    model = AutoModelForSequenceClassification.from_pretrained(BASE, **pinned).float()
    labels = [ALIASES[model.config.id2label[i].lower()] for i in range(3)]
model.config.id2label = dict(enumerate(labels))
model.config.label2id = {l: i for i, l in enumerate(labels)}
tok = AutoTokenizer.from_pretrained(BASE, **pinned)
model.to(DEVICE)


def batches(rows, shuffle):
    idx = np.random.permutation(len(rows)) if shuffle else np.arange(len(rows))
    for i in range(0, len(rows), args.batch):
        b = [rows[j] for j in idx[i:i + args.batch]]
        enc = tok([p["premise"] for p in b], [p["claim"] for p in b], truncation="only_first", max_length=args.max_length,
                  padding=True, return_tensors="pt").to(DEVICE)
        enc["labels"] = torch.tensor([labels.index(p["label"]) for p in b], device=DEVICE)
        yield enc


@torch.no_grad()
def calib_loss():
    model.eval()
    total = 0.0
    for enc in batches(calib, False):
        total += model(**enc).loss.item() * len(enc["labels"])
    model.train()
    return total / len(calib)


opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * ((len(fit) + args.batch - 1) // args.batch) // args.accumulate
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
history, best, start = [{"epoch": 0, "calib_loss": calib_loss()}], None, time.time()
out = MODELS / f"scifact-{name}"
print(history[-1], flush=True)
model.train()
for epoch in range(1, args.epochs + 1):
    for step, enc in enumerate(batches(fit, True), 1):
        loss = model(**enc).loss / args.accumulate
        loss.backward()
        if step % args.accumulate == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if DEVICE.type == "mps" and step % 50 == 0:
            torch.mps.empty_cache()
    history.append({"epoch": epoch, "calib_loss": calib_loss(), "minutes": round((time.time() - start) / 60, 1)})
    print(history[-1], flush=True)
    if best is None or history[-1]["calib_loss"] < best:
        best = history[-1]["calib_loss"]
        model.save_pretrained(out); tok.save_pretrained(out)

json.dump(manifest(recipe=args.recipe, base=BASE, base_revision=pinned["revision"], args=vars(args), labels=labels, train_pairs=len(fit),
                   calib_pairs=len(calib), history=history, selected_epoch=min(history[1:], key=lambda h: h["calib_loss"])["epoch"]),
          open(RESULTS / f"train_{name}.json", "w"), indent=2)
print("saved", out)
