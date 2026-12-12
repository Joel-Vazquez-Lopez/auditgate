# AuditGate: Rust core + Python model service in one image (CPU inference). Run it with compose.yaml.
#
# The fine-tuned verifier is not in the image: it is mounted at /app/models. Public Hub models are
# downloaded on first use at the revisions pinned in config/models.v1.json and cached in a volume.

FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY config ./config
COPY demo ./demo
RUN cargo build --release --locked

FROM python:3.13-slim-bookworm
RUN useradd --create-home --uid 1000 app && mkdir -p /app/audit /app/models /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 AUDITGATE_DEVICE=cpu HF_HOME=/home/app/.cache/huggingface \
    AUDITGATE_CORPUS=examples/corpus.jsonl AUDITGATE_POLICY=config/policy.v2.json
COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY model_service ./model_service
COPY config ./config
COPY examples ./examples
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --from=builder /app/target/release/auditgate /usr/local/bin/auditgate
USER app
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:3000/health')"
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
