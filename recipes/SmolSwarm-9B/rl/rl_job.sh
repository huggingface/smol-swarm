#!/usr/bin/env bash
# Runs inside the HF Job started by recipes/launch_rl.sh, from the staged copy of the repository.
# GPUs 4-7 serve the model with vLLM; GPUs 0-3 train it with TRL's async_grpo_swarm example. Every agent runs in its
# own HF Sandbox and reaches its team's message board through board_router.py on the job's public port 8790.
# Usage: rl_job.sh CONFIG [trainer arguments]
set -euo pipefail
config=$(realpath "$1"); shift

# 1. Environment: uv, the pinned requirements, and TRL (staged by the launcher, or cloned at TRL_REF).
apt-get update -qq && apt-get install -y -qq curl git >/dev/null
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
[[ -d trl ]] || git clone -q --depth 1 --branch "${TRL_REF:-main}" https://github.com/huggingface/trl trl
uv venv -q -p 3.12 /env
uv pip install -q --python /env/bin/python -r recipes/SmolSwarm-9B/rl/requirements.txt
uv pip install -q --python /env/bin/python --no-deps -e trl
export PATH="/env/bin:$PATH" VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 TRL_EXPERIMENTAL_SILENCE=1
example=trl/examples/async_grpo_swarm
model=$(python -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['model_name_or_path'])" "$config")

# 2. Board router: the sandboxes post to their boards through the job's public URL.
python $example/board_router.py --port 8790 &
export LEGION_PUBLIC_URL="https://$JOB_ID--8790.hf.jobs"

# 3. vLLM on GPUs 4-7, 4 data-parallel engines; wait until it is healthy.
CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_SERVER_DEV_MODE=1 vllm serve "$model" --port 8000 --data-parallel-size 4 \
  --max-model-len 32768 --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --logprobs-mode processed_logprobs --weight-transfer-config '{"backend":"nccl"}' --gpu-memory-utilization 0.8 \
  --enable-prefix-caching >/tmp/vllm.log 2>&1 &
vllm=$!
trap 'kill $vllm 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:8000/health >/dev/null; do
  kill -0 $vllm 2>/dev/null || { tail -50 /tmp/vllm.log; exit 1; }
  sleep 5
done
echo "vLLM up: $(curl -s http://127.0.0.1:8000/get_world_size)"

# 4. Trainer on GPUs 0-3. TOKEN_TURNS and SAMPLER_LOGPROBS send the agents' calls to vLLM as token ids and return the
# sampler's log-probs; PIN_ENGINES keeps each agent on one engine so its prompt stays in the prefix cache.
cd $example
CUDA_VISIBLE_DEVICES=0,1,2,3 TOKEN_TURNS=1 SAMPLER_LOGPROBS=1 PIN_ENGINES=4 accelerate launch \
  --config_file ../../trl/accelerate_configs/fsdp2.yaml --num_processes 4 \
  async_grpo_swarm.py --config "$config" --vllm_server_base_url http://127.0.0.1:8000 "$@"
