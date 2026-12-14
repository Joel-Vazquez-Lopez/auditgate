"""Fine-tunes the groundedness verifier on MiniCheck's public training data (C2D + D2C, 14.4K pairs, MIT).

    .venv/bin/python eval/train_grounding.py --base nli-generic   # -> models/grounding-generic
    .venv/bin/python eval/train_grounding.py --base nli-fact      # -> models/grounding-fact

The 3-way NLI head is kept (labels renamed as in train_verifier.py). The data is binary, so the loss is binary
cross-entropy on p(supported) = softmax(logits)[supported]: mass on "contradicted" and on "insufficient evidence"
both count as not supported. 5% of the pairs (fixed seed, saved in results/grounding/heldout_ids.json) choose the
epoch; nothing from LLM-AggreFact is used here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/groundedness/C2D-and-D2C-MiniCheck/data"
OUT = ROOT / "results/grounding"


def binary_loss(logits: torch.Tensor, y: torch.Tensor, sup_index: int) -> torch.Tensor:
    """Mean binary cross-entropy of p(supported) against y (1 = supported)."""
    p = torch.softmax(logits.float(), dim=-1)[:, sup_index].clamp(1e-6, 1 - 1e-6)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


def load_pairs():
    import pandas as pd
    rows = []
    for f in sorted(DATA.glob("*.parquet")):
        for i, r in pd.read_parquet(f).reset_index(drop=True).iterrows():
            rows.append({"file": f.name.split("-")[0], "row": int(i), "premise": r["doc"], "claim": r["claim"],
                         "y": float(r["label"])})
    return rows


def heldout_split(rows, seed):
    path = OUT / "heldout_ids.json"
    if path.exists():
        held = {tuple(k) for k in json.loads(path.read_text())["heldout"]}
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(rows))[: round(0.05 * len(rows))]
        held = {(rows[i]["file"], rows[i]["row"]) for i in idx}
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": seed, "fraction": 0.05, "heldout": sorted(held)}))
    fit = [r for r in rows if (r["file"], r["row"]) not in held]
    return fit, [r for r in rows if (r["file"], r["row"]) in held]


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from common import ALIASES, DEVICE, MODELS, manifest, model_source

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["nli-generic", "nli-fact"], required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accumulate", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    short = args.base.split("-")[1]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    fit, held = heldout_split(load_pairs(), args.seed)
    base, pinned = model_source(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(base, **pinned).float()
    labels = [ALIASES[model.config.id2label[i].lower()] for i in range(3)]
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {l: i for i, l in enumerate(labels)}
    sup = labels.index("supported")
    tok = AutoTokenizer.from_pretrained(base, **pinned)
    model.to(DEVICE)

    def batches(rows, shuffle):
        idx = np.random.permutation(len(rows)) if shuffle else np.arange(len(rows))
        for i in range(0, len(rows), args.batch):
            b = [rows[j] for j in idx[i:i + args.batch]]
            enc = tok([r["premise"] for r in b], [r["claim"] for r in b], truncation="only_first",
                      max_length=args.max_length, padding=True, return_tensors="pt").to(DEVICE)
            yield enc, torch.tensor([r["y"] for r in b], device=DEVICE)

    @torch.no_grad()
    def held_loss():
        model.eval()
        total = 0.0
        for enc, y in batches(held, False):
            total += binary_loss(model(**enc).logits, y, sup).item() * len(y)
        model.train()
        return total / len(held)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(fit) + args.batch - 1) // args.batch) // args.accumulate
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    out = MODELS / f"grounding-{short}"
    history, start = [{"epoch": 0, "heldout_loss": held_loss()}], time.time()
    print(history[-1], f"fit={len(fit)} heldout={len(held)}", flush=True)
    model.train()
    for epoch in range(1, args.epochs + 1):
        for step, (enc, y) in enumerate(batches(fit, True), 1):
            (binary_loss(model(**enc).logits, y, sup) / args.accumulate).backward()
            if step % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if DEVICE.type == "mps" and step % 50 == 0:
                torch.mps.empty_cache()
            if step % 500 == 0:
                print(f"epoch {epoch} step {step} {round((time.time() - start) / 60, 1)} min", flush=True)
        history.append({"epoch": epoch, "heldout_loss": held_loss(), "minutes": round((time.time() - start) / 60, 1)})
        print(history[-1], flush=True)
        if history[-1]["heldout_loss"] <= min(h["heldout_loss"] for h in history[1:]):
            model.save_pretrained(out); tok.save_pretrained(out)
        elif epoch > 1:
            break  # held-out loss went up: keep the best epoch already saved

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(manifest(base=base, base_revision=pinned["revision"], args=vars(args), labels=labels, fit_pairs=len(fit),
                       heldout_pairs=len(held), history=history,
                       selected_epoch=min(history[1:], key=lambda h: h["heldout_loss"])["epoch"]),
              open(OUT / f"train_{short}.json", "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
