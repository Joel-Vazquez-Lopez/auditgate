# AuditGate on a Hugging Face Space (Docker SDK). Assembled by scripts/build_space.sh; not for local use
# (use the Dockerfile at the repository root with compose.yaml there).
#
# Differs from the local image: both verifiers and the relevance model are downloaded while building, so the
# first visitor does not wait; the SciFact abstracts are the evidence for science claims; checks are limited per visitor and per
# hour; web search stays off (no TAVILY_API_KEY is set).

FROM rust:1-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY config ./config
COPY demo ./demo
RUN cargo build --release --locked

FROM python:3.13-slim-bookworm
ARG VERIFIER_REPO=Jovaz/auditgate-verifier
ARG VERIFIER_REVISION=main
ARG GROUNDING_REPO=Jovaz/auditgate-groundedness
ARG GROUNDING_REVISION=main
RUN useradd --create-home --uid 1000 app && mkdir -p /app/audit /app/models /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 AUDITGATE_DEVICE=cpu HF_HOME=/home/app/.cache/huggingface \
    AUDITGATE_CORPUS=evidence/scifact_corpus.jsonl AUDITGATE_POLICY=config/policy.v2.json \
    AUDITGATE_BEHIND_PROXY=true AUDITGATE_VISITOR_CHECKS_PER_HOUR=20 AUDITGATE_TOTAL_CHECKS_PER_HOUR=300 \
    AUDITGATE_MAX_CONCURRENT=2
COPY requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY model_service ./model_service
COPY config ./config
COPY examples ./examples
COPY evidence ./evidence
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --from=builder /app/target/release/auditgate /usr/local/bin/auditgate
USER app
RUN python -c "from huggingface_hub import snapshot_download as get; \
get('${VERIFIER_REPO}', revision='${VERIFIER_REVISION}', local_dir='models/scifact-pipeline', allow_patterns=['*.json', '*.safetensors']); \
get('${GROUNDING_REPO}', revision='${GROUNDING_REVISION}', local_dir='models/grounding-fact', allow_patterns=['*.json', '*.safetensors'])" \
 && python -c "from model_service import app as a; a.classifier('scifact-pipeline'); a.classifier('grounding-fact'); a.cross_encoder('msmarco-minilm')"
EXPOSE 3000
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
