"""AuditGate model service: the only component that runs neural models.

    .venv/bin/uvicorn model_service.app:app --host 127.0.0.1 --port 8001

Models are registered in config/models.v1.json (with pinned Hub revisions) and loaded lazily on first
use, so the service starts quickly and only holds the models a deployment calls. Every response names
the model and its revision so the Rust core can record them in audit records.

v1 endpoints (used by the Rust core):
    GET  /health          device, registry and loaded models
    POST /v1/relevance    {claim, passages}         -> {scores, model}
    POST /v1/verify       {model, claim, premises}  -> {logits [supported, contradicted, insufficient_evidence], model}
Claim extraction (policy `extraction: model`): POST /extract, /faithfulness, /verifiability
Legacy endpoints kept for the earlier pipeline: POST /verify, /rerank
"""
import hashlib
import json
import math
import os
import resource
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = json.loads((ROOT / "config/models.v1.json").read_text())
CLASSES = ["supported", "contradicted", "insufficient_evidence"]
ALIASES = {
    "entailment": "supported", "supported": "supported", "contradiction": "contradicted",
    "contradicted": "contradicted", "neutral": "insufficient_evidence", "insufficient_evidence": "insufficient_evidence",
}
DEVICE = torch.device(os.environ.get("AUDITGATE_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
MAX_LENGTH = 256
MAX_ITEMS = 256
lock = Lock()
app = FastAPI(title="AuditGate model service", version="1.0")


def resolve(name: str) -> dict:
    if name not in REGISTRY["models"]:
        raise HTTPException(404, f"unknown model '{name}'; registered: {sorted(REGISTRY['models'])}")
    entry = dict(REGISTRY["models"][name])
    source = entry["source"]
    if source.startswith("./"):
        local = ROOT / source[2:]
        if not local.exists():
            raise HTTPException(503, f"model '{name}' is not available locally ({local}); see docs/MODELS.md")
        entry["path"], entry["local"] = str(local), True
    else:
        entry["path"], entry["local"] = source, False
    return entry


def hub_kwargs(entry: dict) -> dict:
    return {} if entry["local"] else {"revision": entry["revision"]}


@lru_cache(maxsize=None)
def revision(name: str) -> str:
    entry = resolve(name)
    if entry["local"]:
        h = hashlib.sha256()
        for f in sorted(Path(entry["path"]).glob("*.safetensors")):
            h.update(f.read_bytes())
        return "local-sha256:" + h.hexdigest()[:16]
    return entry["revision"]


@lru_cache(maxsize=None)
def classifier(name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    entry = resolve(name)
    tok = AutoTokenizer.from_pretrained(entry["path"], **hub_kwargs(entry))
    model = AutoModelForSequenceClassification.from_pretrained(entry["path"], **hub_kwargs(entry)).to(DEVICE).eval()
    order = [ALIASES.get(model.config.id2label[i].lower(), model.config.id2label[i]) for i in range(model.config.num_labels)]
    return tok, model, order


@lru_cache(maxsize=None)
def cross_encoder(name: str):
    from sentence_transformers import CrossEncoder
    entry = resolve(name)
    return CrossEncoder(entry["path"], device=str(DEVICE), **hub_kwargs(entry))


@lru_cache(maxsize=None)
def seq2seq(name: str):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    entry = resolve(name)
    tok = AutoTokenizer.from_pretrained(entry["path"], use_fast=False, **hub_kwargs(entry))
    model = AutoModelForSeq2SeqLM.from_pretrained(entry["path"], **hub_kwargs(entry)).to(DEVICE).eval()
    return tok, model


def info(name: str) -> dict:
    return {"name": name, "revision": revision(name)}


def encode_pairs(tok, premises: list[str], hypotheses: list[str], max_length: int):
    """Premise/hypothesis pairs cut to max_length by trimming the premise. A pair whose hypothesis alone is too long
    for that is cut on both sides instead (longest_first); every other pair is encoded exactly as on its own."""
    try:
        return tok(premises, hypotheses, truncation="only_first", max_length=max_length, padding=True,
                   return_tensors="pt")
    except Exception:
        encoded = []
        for p, h in zip(premises, hypotheses):
            try:
                encoded.append(tok(p, h, truncation="only_first", max_length=max_length))
            except Exception:
                encoded.append(tok(p, h, truncation="longest_first", max_length=max_length))
        return tok.pad(encoded, return_tensors="pt")


@torch.no_grad()
def nli_logits(name: str, premises: list[str], hypotheses: list[str]) -> list[list[float | None]]:
    """Logits in CLASSES order; None where the model has no such class (e.g. a 2-class verifier)."""
    tok, model, order = classifier(name)
    max_length = resolve(name).get("max_length", MAX_LENGTH)  # per model; 256 unless the registry says otherwise
    out = []
    for i in range(0, len(premises), 16):
        enc = encode_pairs(tok, premises[i:i + 16], hypotheses[i:i + 16], max_length).to(DEVICE)
        with lock:
            logits = model(**enc).logits.float().cpu().tolist()
        for row in logits:
            mapped = [None, None, None]
            for j, label in enumerate(order):
                if label in CLASSES:
                    mapped[CLASSES.index(label)] = row[j]
            out.append(mapped)
    return out


def softmax3(row: list[float | None]) -> list[float]:
    m = max(v for v in row if v is not None)
    e = [math.exp(v - m) if v is not None else 0.0 for v in row]
    return [x / sum(e) for x in e]


class RelevanceRequest(BaseModel):
    model: str = REGISTRY["defaults"]["relevance"]
    claim: str = Field(min_length=1)
    passages: list[str] = Field(max_length=MAX_ITEMS)


class VerifyRequest(BaseModel):
    model: str = REGISTRY["defaults"]["verifier"]
    claim: str = Field(min_length=1)
    premises: list[str] = Field(max_length=MAX_ITEMS)


def memory() -> dict:
    """Peak resident memory of this process and, on Apple GPUs, memory currently held by the Metal driver."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"peak_rss_bytes": peak,
            "mps_driver_bytes": torch.mps.driver_allocated_memory() if DEVICE.type == "mps" else None}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": str(DEVICE), "registry": REGISTRY["version"], "defaults": REGISTRY["defaults"],
            "memory": memory(),
            "loaded": {"classifiers": classifier.cache_info().currsize, "cross_encoders": cross_encoder.cache_info().currsize,
                       "seq2seq": seq2seq.cache_info().currsize},
            "models": {n: {"kind": m["kind"], "source": m["source"]} for n, m in REGISTRY["models"].items()}}


@app.post("/v1/relevance")
def relevance(request: RelevanceRequest) -> dict:
    name = request.model
    if not request.passages:
        return {"scores": [], "model": info(name)}
    if resolve(name)["kind"] == "nli":
        # NLI-based relevance: 1 - p(insufficient evidence).
        rows = nli_logits(name, request.passages, [request.claim] * len(request.passages))
        scores = [1.0 - softmax3(row)[2] for row in rows]
    else:
        with lock:
            scores = cross_encoder(name).predict([[request.claim, p] for p in request.passages]).tolist()
    return {"scores": [float(s) for s in scores], "model": info(name)}


@app.post("/v1/verify")
def verify_v1(request: VerifyRequest) -> dict:
    if not request.premises:
        return {"logits": [], "model": info(request.model)}
    return {"logits": nli_logits(request.model, request.premises, [request.claim] * len(request.premises)),
            "model": info(request.model)}


# ---------------------------------------------------------------- claim extraction

class ExtractionSource(BaseModel):
    id: int
    text: str


class ExtractionRequest(BaseModel):
    sources: list[ExtractionSource]


class FaithfulnessRequest(BaseModel):
    source: str
    candidate: str


class VerifiabilityRequest(BaseModel):
    text: str


@app.post("/extract")
@torch.no_grad()
def extract(request: ExtractionRequest) -> dict:
    tok, model = seq2seq(REGISTRY["defaults"]["extractor"])
    claims = []
    for source in request.sources:
        enc = tok(source.text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        with lock:
            generated = tok.decode(model.generate(**enc, max_new_tokens=128)[0], skip_special_tokens=True)
        for claim in (c.strip() for c in generated.split(".")):
            if claim:
                claims.append({"text": claim + ".", "source_id": source.id, "kind": "verifiable"})
    return {"claims": claims}


@app.post("/faithfulness")
def faithfulness(request: FaithfulnessRequest) -> dict:
    # Unchanged rule: the candidate must be entailed by its source (p >= 0.90) and keep conditionals.
    p = softmax3(nli_logits("nli-generic", [request.source], [request.candidate])[0])
    scores = {"contradiction": p[1], "entailment": p[0], "neutral": p[2]}
    lost_conditional = request.source.lower().startswith("if ") and not request.candidate.lower().startswith("if ")
    return {"decision": "unsafe" if lost_conditional or scores["entailment"] < 0.90 else "faithful", "scores": scores}


@app.post("/verifiability")
@torch.no_grad()
def verifiability(request: VerifiabilityRequest) -> dict:
    name = REGISTRY["defaults"]["verifiability"]
    try:
        tok, model, _ = classifier(name)
    except HTTPException:
        # Trained weights are not distributed: treat every claim as verifiable and say so.
        return {"kind": "VERIFIABLE", "confidence": 0.0, "mode": "fallback-all-verifiable"}
    enc = tok(request.text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(DEVICE)
    with lock:
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    k = int(torch.argmax(probs))
    return {"kind": model.config.id2label[k], "confidence": float(probs[k]), "mode": name}


# ---------------------------------------------------------------- legacy endpoints

class LegacyVerificationRequest(BaseModel):
    claim: str
    evidence: list[str]


class RerankerRequest(BaseModel):
    claim: str
    passages: list[str]


@app.post("/verify")
def verify_legacy(request: LegacyVerificationRequest) -> dict:
    results = []
    rows = nli_logits("nli-generic", request.evidence, [request.claim] * len(request.evidence)) if request.evidence else []
    for row in rows:
        p = softmax3(row)
        scores = {"contradicted": p[1], "supported": p[0], "insufficient_evidence": p[2]}
        label = max(scores, key=scores.get)
        results.append({"label": label, "confidence": scores[label], "scores": scores})
    return {"results": results}


@app.post("/rerank")
def rerank(request: RerankerRequest) -> dict:
    if not request.passages:
        return {"scores": []}
    with lock:
        scores = cross_encoder("msmarco-minilm").predict([[request.claim, p] for p in request.passages])
    return {"scores": [float(s) for s in scores]}
