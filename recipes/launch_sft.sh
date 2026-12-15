#!/usr/bin/env bash
set -euo pipefail
dry=false
config=""
template=""
accelerate=""
args=()
while (($#)); do
  case "$1" in
    --dry-run) dry=true ;;
    --help|-h) echo "Usage: $0 [--dry-run] [--namespace OWNER] [--config YAML] [--chat-template JINJA] [--accelerate-config YAML] [sft.py arguments]"; exit 0 ;;
    --namespace) HF_NAMESPACE=${2:?Missing Hub namespace}; shift ;;
    --namespace=*) HF_NAMESPACE=${1#*=} ;;
    --config) config=${2:?Missing SFT config path}; shift ;;
    --config=*) config=${1#*=} ;;
    --chat-template) template=${2:?Missing chat template path}; shift ;;
    --chat-template=*) template=${1#*=} ;;
    --accelerate-config) accelerate=${2:?Missing Accelerate config path}; shift ;;
    --accelerate-config=*) accelerate=${1#*=} ;;
    *) args+=("$1") ;;
  esac
  shift
done
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
# Stage only explicitly selected files alongside the committed source.
if [[ -n "$template" ]]; then
  cp -- "$template" "$stage/selected-chat-template.jinja"
  args+=(--chat-template selected-chat-template.jinja)
fi
if [[ -n "$config" ]]; then
  cp -- "$config" "$stage/selected-sft.yaml"
  args+=(--config selected-sft.yaml)
fi
if [[ -n "$accelerate" ]]; then
  cp -- "$accelerate" "$stage/selected-accelerate.yaml"
  accelerate=selected-accelerate.yaml
else
  accelerate=recipes/accelerate_configs/fsdp2.yaml
fi
cd "$(dirname "$0")/.."
git archive "${GIT_REVISION:-HEAD}" pyproject.toml uv.lock recipes scripts/sft.py smol_swarm evaluation/benchmarks.yaml | tar -x -C "$stage"
job=(hf jobs run --flavor "${FLAVOR:-h200x8}" --timeout "${TIMEOUT:-48h}" --secrets HF_TOKEN
     --volume "$stage:/source:ro" --env FLA_TILELANG=0)
if [[ -z "${HF_NAMESPACE:-}" ]]; then
  if "$dry"; then
    HF_NAMESPACE=your-username
  else
    HF_NAMESPACE=$(python -c 'from smol_swarm import namespace; print(namespace())')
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
  accelerate_config=$1
  shift
  uv run --no-sync accelerate launch --config_file "$accelerate_config" scripts/sft.py "$@"
' train "$accelerate" "${args[@]}")
if "$dry"; then
  printf '%q ' "${job[@]}"
  printf '\n'
else
  "${job[@]}"
fi
