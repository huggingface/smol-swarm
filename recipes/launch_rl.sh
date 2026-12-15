#!/usr/bin/env bash
# Launch an RL run on one HF Job (h200x8) with HF Sandboxes, on TRL's async_grpo_swarm example.
# Usage: TRL_DIR=path/to/trl [TRL_REVISION=HEAD] launch_rl.sh [--dry-run] CONFIG [trainer arguments]
set -euo pipefail
dry=false
[[ "${1:-}" == --dry-run ]] && { dry=true; shift; }
config=${1:?Usage: launch_rl.sh [--dry-run] CONFIG [trainer arguments]}; shift
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -- "$config" "$stage/selected-rl.yaml"
mkdir "$stage/trl"
git -C "${TRL_DIR:?Set TRL_DIR to a TRL checkout with the async_grpo_swarm example}" archive "${TRL_REVISION:-HEAD}" \
  | tar -x -C "$stage/trl"
cd "$(dirname "$0")/.."
git archive "${GIT_REVISION:-HEAD}" recipes/SmolSwarm-9B/rl | tar -x -C "$stage"
job=(hf jobs run --flavor "${FLAVOR:-h200x8}" --timeout "${TIMEOUT:-2h}" --secrets HF_TOKEN --expose-public 8790
     --volume "$stage:/source:ro" --label project=rl --detach
     nvidia/cuda:13.0.1-devel-ubuntu24.04 -- bash -ec '
  mkdir /training && cp -r /source/. /training/ && cd /training
  exec bash recipes/SmolSwarm-9B/rl/rl_job.sh selected-rl.yaml "$@"' train "$@")
if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; else "${job[@]}"; fi
