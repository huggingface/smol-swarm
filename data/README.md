# Distill collaborative traces

## Deploy a controller

Run from the repository root after `uv sync --locked`. Set secrets in your environment using your secret manager.

- `HF_TOKEN` needs permission to run Jobs and Sandboxes and manage your repositories, Spaces and Buckets. Configure a Git credential helper for huggingface.co so Harbor can discover private training tasks.
- `HF_INFERENCE_TOKEN` should be a separate, limited token able to access the model Job's proxy. Agents receive this token.
- For AoPS, set `JUDGE_API_KEY` to a separate HF token with Inference Providers access. The verifier uses the HF router settings below. For training and SmallMath alone, omit all three judge flags.

```bash
source .venv/bin/activate
export HF_NAMESPACE="${HF_NAMESPACE:-$(python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"
export LEGION_TOKEN="$(openssl rand -hex 24)"
export JUDGE_BASE_URL=https://router.huggingface.co/v1
export JUDGE_MODEL=openai/gpt-oss-120b
for bucket in legion smol-swarm-traces smol-swarm-evals; do
  hf buckets create "$HF_NAMESPACE/$bucket" --private --exist-ok
done
git clone https://github.com/huggingface/legion.git runs/legion
git -C runs/legion checkout --detach e232b7eee4de9c858996434170a9b838b2e5a8a2
export LEGION_WHEEL_URL="$(runs/legion/scripts/publish-wheel.sh "hf://buckets/$HF_NAMESPACE/legion/dist")"
runs/legion/scripts/deploy-job.sh "$LEGION_WHEEL_URL" --group smol-swarm --namespace "$HF_NAMESPACE" \
  --secret HF_INFERENCE_TOKEN --secret JUDGE_API_KEY --secret JUDGE_BASE_URL --secret JUDGE_MODEL
```

Export the printed `LEGION_URL` in this shell, retain `LEGION_TOKEN` securely and use a dedicated controller. The controller and workers run on HF Jobs. Local Python commands coordinate runs, process exports and submit training. The controller defaults to a 48-hour lifetime. Check the [deployment guide](https://github.com/huggingface/legion/blob/e232b7eee4de9c858996434170a9b838b2e5a8a2/docs/deploy-job.md) before renewing it. Cancel the controller Job when finished. The deployment script's `--down` option also deletes controller state.

Each team deploys a unique **public board Space** because isolated agents must reach it without the owner's credentials. Use only problems suitable for this setting. The board's backing bucket is private. Review and remove finished board Spaces and their snapshot buckets when no longer needed. The runner tears down its swarm and model server after export, leaving the shared controller up.

## Generate

Start with the [quickstart commands](../README.md#1-generate-training-conversations). Each JSONL row contains a unique lowercase `task` slug (letters, digits and hyphens, starting with a letter, at most 31 characters), a `problem` string and a `reference` answer. Keep evaluation tasks separate. Choose fresh output paths for each run.

`generate/run.py` writes Harbor tasks to your private `smol-swarm-tasks` dataset. The answer is in the separate verifier environment. The sandbox uses the public [image digest](../evaluation/benchmarks.yaml) embedded in the benchmark tasks. The runner pins the uploaded commit and expands [sweep.yaml](generate/sweep.yaml) once per problem. The pinned Legion sweep scheduler requires Slurm, so the runner submits each cell through `legion launch` on HF Jobs, one at a time. The [team](generate/team.yaml) shares a message board and uses four Qwen agents.

Raw runs go to `hf://buckets/${HF_NAMESPACE}/smol-swarm-traces`. The runner saves redacted Harbor exports locally in `runs/traces/<task>` and under `exports/<task-revision>/<task>` in the bucket. To restore an export, use `hf buckets sync` with its printed bucket prefix and a fresh local directory.

## Grade and filter

1. `grade.py` reads each export's `index.jsonl` and latest ATIF trajectory per agent. It grades stripped exact answers, optionally calling an HF chat model via `--judge MODEL_ID` on mismatches. Team correctness follows the selector, with strict majority as fallback.
2. `filter/clean_collab.py` rejects failed Trials, missing problems or answers, malformed messages or tool pairs, missing dialogue, unfinished user turns, redacted content and three repeated assistant responses. The relaxed collaboration rule keeps a correct agent with at least one board read, post or wait, even if the team answer was wrong. It requires a nonempty TRL assistant mask and at most 131,072 templated tokens.
3. `filter/decontaminate.py` reads all pinned benchmark instructions. It drops exact matches and matches after Unicode normalization, case folding and removal of whitespace and math delimiters. Paraphrases can survive.
4. `to_messages.py` pairs tool calls and responses by ID. Only `messages` enter the training split. Use `--push` to publish the private `smol-swarm-sft` dataset under configuration `clean_relaxed_collab`. Inspect samples and data rights before uploading.

The optional chat judge sends the problem, submitted answer and reference to the selected inference provider. Omit it for offline exact grading.
