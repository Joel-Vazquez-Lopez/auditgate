"""Shared helpers for the v1 experiments: data loading, verifier inference with a uniform
label order, metrics and run manifests."""
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/eval"
RESULTS = ROOT / "results/v1"
CACHE = RESULTS / "cache"
MODELS = ROOT / "models"
CLASSES = ["supported", "contradicted", "insufficient_evidence"]  # uniform output order
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Map each model's own label names onto CLASSES.
ALIASES = {
    "entailment": "supported", "supported": "supported", "support": "supported",
    "contradiction": "contradicted", "contradicted": "contradicted", "refutes": "contradicted",
    "neutral": "insufficient_evidence", "insufficient_evidence": "insufficient_evidence",
    "not_entailment": "insufficient_evidence",
}

VERIFIERS = {
    "nli-generic": "cross-encoder/nli-deberta-v3-base",
    "nli-fact": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "scifact-2class": str(MODELS / "scifact-2class"),
    "scifact-3class": str(MODELS / "scifact-3class"),
}


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def load(name):
    return jsonl(DATA / f"{name}.jsonl")


def git_commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def manifest(**extra):
    data_manifest = json.load(open(DATA / "manifest.json"))
    return {"commit": git_commit(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "machine": platform.machine(),
            "platform": platform.platform(), "torch": torch.__version__, "device": str(DEVICE),
            "dataset_sha256": data_manifest["sha256"], **extra}


def model_revision(path_or_id):
    p = Path(path_or_id)
    if p.exists():
        h = hashlib.sha256()
        for f in sorted(p.glob("*.safetensors")):
            h.update(f.read_bytes())
        return "local-sha256:" + h.hexdigest()[:16]
    try:
        from huggingface_hub import model_info
        return model_info(path_or_id).sha
    except Exception:  # offline
        return "unknown"


def load_verifier(name):
    path = VERIFIERS[name]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
    order = [ALIASES[model.config.id2label[i].lower()] for i in range(model.config.num_labels)]
    return tok, model, order


@torch.no_grad()
def verifier_logits(name, pairs, batch_size=16, max_length=256):
    """Returns logits in CLASSES order; a missing class (2-class model) gets -inf. Cached on disk."""
    key = hashlib.sha1(json.dumps([name, [(p["premise"], p["claim"]) for p in pairs]]).encode()).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"logits_{name}_{key}.npy"
    if path.exists():
        return np.load(path)
    tok, model, order = load_verifier(name)
    out = np.full((len(pairs), 3), -np.inf, dtype=np.float64)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        enc = tok([p["premise"] for p in batch], [p["claim"] for p in batch], truncation="only_first",
                  max_length=max_length, padding=True, return_tensors="pt").to(DEVICE)
        logits = model(**enc).logits.float().cpu().numpy()
        for j, cls in enumerate(order):
            out[i:i + len(batch), CLASSES.index(cls)] = logits[:, j]
    np.save(path, out)
    return out


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, y):
    """Temperature scaling: minimise NLL on held-out calibration data (grid + refinement)."""
    def nll(t):
        p = softmax(logits, t)
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    best = min(grid, key=nll)
    fine = np.linspace(best * 0.9, best * 1.1, 200)
    return float(min(fine, key=nll))


def metrics(probs, y, classes=(0, 1, 2)):
    pred = probs.argmax(1)
    f1s = []
    for c in classes:
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    conf = probs.max(1)
    correct = pred == y
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    onehot = np.eye(3)[y]
    return {"n": int(len(y)), "accuracy": float(correct.mean()), "macro_f1": float(np.mean(f1s)),
            "f1_per_class": {CLASSES[c]: float(f) for c, f in zip(classes, f1s)},
            "ece": float(ece), "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
            "nll": float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))}
