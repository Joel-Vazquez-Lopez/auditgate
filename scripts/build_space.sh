#!/bin/sh
# Assembles the files of the Hugging Face Space in one folder (default: target/space), ready for
#   hf upload <user>/auditgate target/space . --repo-type space
# Needs data/eval/scifact_corpus.jsonl (eval/build_datasets.py). Copies source only: no models, no results.
set -eu
cd "$(dirname "$0")/.."
out=${1:-target/space}
test -f data/eval/scifact_corpus.jsonl || { echo "missing data/eval/scifact_corpus.jsonl: run eval/build_datasets.py" >&2; exit 1; }
rm -rf "$out" && mkdir -p "$out/docker" "$out/evidence"
cp -R Cargo.toml Cargo.lock LICENSE requirements.txt src config demo model_service examples "$out/"
cp docker/entrypoint.sh "$out/docker/"
cp data/eval/scifact_corpus.jsonl "$out/evidence/"
cp deploy/space/Dockerfile deploy/space/README.md "$out/"
find "$out" \( -name __pycache__ -o -name '*.pyc' -o -name .DS_Store \) -prune -exec rm -rf {} +
echo "$out"
