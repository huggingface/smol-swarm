#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dry=false
case "${1:-}" in
  --dry-run) dry=true; shift ;;
  --help|-h) echo "Usage: $0 [--dry-run] [sft.py arguments]"; exit 0 ;;
esac
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
# Only ship tracked recipe inputs, never the working tree or its credentials.
git archive "${GIT_REVISION:-HEAD}" pyproject.toml uv.lock recipes scripts/sft.py smol_swarm evaluation/benchmarks.yaml | tar -x -C "$stage"
job=(hf jobs run --flavor "${FLAVOR:-h200x8}" --timeout "${TIMEOUT:-48h}" --secrets HF_TOKEN
     --volume "$stage:/source:ro" --env FLA_TILELANG=0)
if [[ -z "${HF_NAMESPACE:-}" ]]; then
  if "$dry"; then
    HF_NAMESPACE=your-username
  else
    HF_NAMESPACE=$(python -c 'from huggingface_hub import whoami; print(whoami()["name"])')
  fi
fi
job+=(--namespace "$HF_NAMESPACE" --env "HF_NAMESPACE=$HF_NAMESPACE"
     --env "TRACKIO_SPACE_ID=$HF_NAMESPACE/smol-swarms-experiments" --label project=sft)
job+=(python:3.12-bookworm bash -ec '
  mkdir /training
  cp -r /source/. /training/
  cd /training
  pip install uv==0.13.15
  uv sync --locked --no-dev
  uv run --no-sync accelerate launch --config_file recipes/accelerate_configs/fsdp2.yaml scripts/sft.py "$@"
' train "$@")
if "$dry"; then
  printf '%q ' "${job[@]}"
  printf '\n'
else
  : "${HF_TOKEN:?Set HF_TOKEN in the environment}"
  "${job[@]}"
fi
