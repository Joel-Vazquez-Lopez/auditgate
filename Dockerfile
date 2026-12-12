# AuditGate: Rust core + Python model service in one image (CPU inference).
#
#   docker build -t auditgate .
#   docker run --rm -p 3000:3000 \
#     -v "$PWD/models:/app/models:ro" \          # fine-tuned verifier (eval/train_verifier.py)
#     -v auditgate-hf:/root/.cache/huggingface \ # Hub model cache, downloaded on first use
#     -v auditgate-audit:/app/audit \            # audit records (hashed by default)
#     auditgate
#
# Open http://localhost:3000. Corpus and policy can be overridden with AUDITGATE_CORPUS / AUDITGATE_POLICY.

FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY config ./config
COPY demo ./demo
RUN cargo build --release --locked

FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 AUDITGATE_DEVICE=cpu \
    AUDITGATE_CORPUS=examples/corpus.jsonl AUDITGATE_POLICY=config/policy.v1.json
COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY model_service ./model_service
COPY config ./config
COPY examples ./examples
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --from=builder /app/target/release/auditgate /usr/local/bin/auditgate
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:3000/health')"
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
