# Distill collaborative traces

## Deploy a controller

Run from the repository root after `uv sync --locked`. Set secrets in your environment using your secret manager.

- `HF_TOKEN` needs permission to run Jobs and Sandboxes and manage your repositories, Spaces and Buckets.
- `HF_INFERENCE_TOKEN` should be a separate, limited token able to access the model Job's proxy. Agents receive this token.
- For AoPS, set `JUDGE_API_KEY` to a separate HF token with Inference Providers access. The verifier uses the HF router settings below. For training and SmallMath alone, omit all three judge flags.
- Use an existing access-controlled runtime bucket for Legion's controller database and raw sessions, which can include credentials. The default is the HF Jobs staging bucket `${HF_NAMESPACE}/jobs-artifacts`. If you have no staging bucket yet, set `LEGION_STATE_BUCKET` to the full ID of a restricted bucket you control. The setup checks its visibility before deployment.

```bash
set -e
source .venv/bin/activate
export HF_NAMESPACE="${HF_NAMESPACE:-$(python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"
export LEGION_TOKEN="$(openssl rand -hex 24)"
export JUDGE_BASE_URL=https://router.huggingface.co/v1
export JUDGE_MODEL=openai/gpt-oss-120b
LEGION_STATE_BUCKET=$(python -c 'from smol_swarm.jobs import runtime_bucket; import os; print(runtime_bucket(os.environ["HF_NAMESPACE"]))')
export LEGION_STATE_BUCKET
python -c 'import os; from huggingface_hub import create_bucket; create_bucket(os.environ["HF_NAMESPACE"] + "/legion", visibility="public", exist_ok=True)'
git clone https://github.com/huggingface/legion.git runs/legion
git -C runs/legion checkout --detach e232b7eee4de9c858996434170a9b838b2e5a8a2
export LEGION_WHEEL_URL="$(runs/legion/scripts/publish-wheel.sh "hf://buckets/$HF_NAMESPACE/legion/dist")"
runs/legion/scripts/deploy-job.sh "$LEGION_WHEEL_URL" --group smol-swarm --namespace "$HF_NAMESPACE" \
  --state-url "hf://buckets/$LEGION_STATE_BUCKET/controller/smol-swarm" \
  --secret HF_INFERENCE_TOKEN --secret JUDGE_API_KEY --secret JUDGE_BASE_URL --secret JUDGE_MODEL
```

Export the printed `LEGION_URL` in this shell, retain `LEGION_TOKEN` securely and use a dedicated controller. The controller and workers run on HF Jobs. Local Python commands coordinate runs, process exports and submit training. The controller defaults to a 48-hour lifetime. Check the [deployment guide](https://github.com/huggingface/legion/blob/e232b7eee4de9c858996434170a9b838b2e5a8a2/docs/deploy-job.md) before renewing it. Cancel the controller Job when finished. The deployment script's `--down` option also deletes controller state.

Each team deploys a unique **public board Space** because isolated agents must reach it without the owner's credentials. Use only problems suitable for this setting. The board service manages its own protected authentication snapshots. After swarm teardown the runner checks the replica ID and removes the temporary Space and its snapshot bucket, including on errors. If a Job fails or cleanup warns, check the printed Space ID and remove leftover resources once the workers have stopped. The runner tears down its swarm and model server after export, leaving the shared controller up.

## Generate

Start with the [quickstart commands](../README.md#1-generate-training-conversations). Each JSONL row contains a unique lowercase `task` slug (letters, digits and hyphens, starting with a letter, at most 31 characters), a `problem` string and a `reference` answer. Keep evaluation tasks separate. Choose fresh output paths for each run.

`generate/run.py` writes Harbor tasks to your public `smol-swarm-tasks` dataset. References are public on the Hub and mounted only in the verifier environment during a Trial. The sandbox uses the public [image digest](../evaluation/benchmarks.yaml) embedded in the benchmark tasks. The runner pins the uploaded commit and expands [sweep.yaml](generate/sweep.yaml) once per problem. The pinned Legion sweep scheduler requires Slurm, so the runner submits each cell through `legion launch` on HF Jobs, one at a time. The [team](generate/team.yaml) shares a message board and uses four Qwen agents.

The runner publishes redacted Harbor exports to `hf://buckets/${HF_NAMESPACE}/smol-swarm-traces/exports/<task-revision>/<task>` and saves a copy in `runs/traces/<task>`. New trace and evaluation buckets are public. Existing repositories and buckets retain their visibility. Generation retains every export with a Trial for each agent, so healthy teammates remain available for grading after a timeout. A failed sync leaves the validated export on disk for another upload. Generation continues after individual failures and reports failed task IDs at exit. Rerun with the same problems and output directory to skip tasks with a local `cell.json` or previously exported `index.jsonl`. Pick a fresh directory when changing the input data. To restore an export, use `hf buckets sync` with its printed bucket prefix and a fresh local directory.

## Grade and filter

1. `grade.py` reads each export's `index.jsonl` and latest ATIF trajectory per agent. It strips math delimiters, boxes, whitespace, numeric thousands separators and trailing punctuation, then checks exact equality and bounded numeric expressions with SymPy (fractions, decimals, arithmetic and square roots). Use `--judge MODEL_ID` for remaining mismatches. After transient retries, unsuccessful or ambiguous judge calls set `judge_failed` and count as incorrect. Permanent HTTP errors such as invalid credentials stop grading immediately. Only a completed run replaces the output, using an atomic rename. Team correctness follows the selector, with strict majority as fallback.
2. `filter/clean_collab.py` rejects failed Trials, missing problems or answers, malformed messages or tool pairs, missing dialogue, unfinished user turns, redacted content and three repeated assistant responses. A Trial fails on an agent exception or an unsuccessful agent outcome. A teammate’s failure alone leaves the Trial eligible. The relaxed collaboration rule keeps a correct agent with at least one board read, post or wait, even if the team answer was wrong. It requires a nonempty TRL assistant mask and at most 131,072 templated tokens.
3. `filter/decontaminate.py` reads all pinned benchmark instructions. It drops exact matches and matches after Unicode normalization, case folding and removal of whitespace and math delimiters. Paraphrases can survive.
4. `to_messages.py` pairs tool calls and responses by ID. The training split contains `messages` and `tools`. Conversion and filtering use the same system prompt, tool schemas and Qwen training template. Empty splits stop before publication. Use `--push` to publish the public `smol-swarm-sft` dataset under configuration `clean_relaxed_collab`. Inspect samples and data rights before uploading.

The optional chat judge sends the problem, submitted answer and reference to the selected inference provider. Omit it for offline grading.

## Conversation context

The leading ATIF system message, trajectory metadata or matching Pi session supplies the prompt. When absent, [pi.json](../smol_swarm/pi.json) provides the default prompt and built-in schemas from [Pi 1.5.0](https://github.com/earendil-works/pi/tree/v1.5.0) under its [MIT license](../smol_swarm/pi.LICENSE). The snapshot uses `createCodingToolDefinitions("/app")` and `buildSystemPrompt` with the tools’ snippets and guidelines. Harbor’s turn budget comes from `limits.agent_max_turns` and is appended once to recovered and fallback prompts. Only `read`, `bash`, `edit` and `write` are native Pi tools. Recorded declarations override their defaults. Agents use the board through `legion-tool` inside Bash, preserving the original command arguments. Pi notices become user context and compaction and branch summaries are excluded from assistant targets.
