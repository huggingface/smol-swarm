#!/usr/bin/env bash
# Launch an RL run of SmolSwarm-9B on one HF Job (h200x8), with every agent in its own HF Sandbox.
# The job runs TRL's async_grpo_swarm example; see recipes/SmolSwarm-9B/rl/README.md.
set -euo pipefail
usage="Usage: $0 [--dry-run] [--namespace OWNER] [--config YAML] [--trl-dir DIR] [trainer arguments]"
dry=false
owner=""
config=$(dirname "$0")/SmolSwarm-9B/rl/smoke.yaml
trl_dir=""
args=()
while (($#)); do
  case "$1" in
    --dry-run) dry=true ;;
    --help|-h) echo "$usage"; exit 0 ;;
    --namespace) owner=${2:?Missing Hub namespace}; shift ;;
    --namespace=*) owner=${1#*=} ;;
    --config) config=${2:?Missing RL config path}; shift ;;
    --config=*) config=${1#*=} ;;
    --trl-dir) trl_dir=${2:?Missing TRL checkout path}; shift ;;
    --trl-dir=*) trl_dir=${1#*=} ;;
    *) args+=("$1") ;;
  esac
  shift
done
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -- "$config" "$stage/selected-rl.yaml"
# TRL: a local checkout if given (committed files at TRL_REVISION), otherwise rl_job.sh clones it from GitHub.
trl_ref=${TRL_REVISION:-swarm-rl-example}
if [[ -n "$trl_dir" ]]; then
  mkdir "$stage/trl"
  git -C "$trl_dir" archive "${TRL_REVISION:-HEAD}" | tar -x -C "$stage/trl"
fi
cd "$(dirname "$0")/.."
git archive "${GIT_REVISION:-HEAD}" recipes/SmolSwarm-9B/rl | tar -x -C "$stage"
if [[ -z "$owner" ]]; then
  if "$dry"; then
    owner=your-username
  else
    owner=$(python -c 'from smol_swarm import namespace; print(namespace())')
  fi
fi
job=(hf jobs run --flavor "${FLAVOR:-h200x8}" --timeout "${TIMEOUT:-2h}" --secrets HF_TOKEN --expose-public 8790
     --volume "$stage:/source:ro" --env TRL_REF="$trl_ref" --namespace "$owner" --label project=rl --detach
     nvidia/cuda:13.0.1-devel-ubuntu24.04 -- bash -ec '
  mkdir /training
  cp -r /source/. /training/
  cd /training
  exec bash recipes/SmolSwarm-9B/rl/rl_job.sh selected-rl.yaml "$@"
' train "${args[@]}")
if "$dry"; then
  printf '%q ' "${job[@]}"
  printf '\n'
else
  "${job[@]}"
fi
