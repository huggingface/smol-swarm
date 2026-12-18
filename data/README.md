# Distill collaborative traces

Run a Legion team on Harbor tasks in HF Sandboxes. Grade each agent, filter the traces and turn the retained conversations into a Hub dataset. The [SFT launcher](../README.md#use-your-own-tasks-and-model) trains the same model with TRL and FSDP2 on HF Jobs, then [Legion evaluation](../evaluation/README.md) measures the swarm on held-out tasks.

Keep training prompts separate from your evaluation tasks. The commands below run from the repository root.

## Deploy a controller

Run from the repository root after `uv sync --locked` and `hf auth login`. Use your secret manager for the separate agent and judge credentials.

- Your logged-in account needs permission to run Jobs and Sandboxes and manage your repositories, Spaces and Buckets.
- `HF_INFERENCE_TOKEN` should be a separate, limited token able to access the model Job's proxy. Agents receive this token.
- For structured AoPS tasks, set the [HF Router judge variables](../evaluation/README.md#aops-structured-judge) before deploying. Use a dedicated token with only Inference Providers access for `JUDGE_API_KEY`. Add `--secret JUDGE_API_KEY --secret JUDGE_BASE_URL --secret JUDGE_MODEL` to the deployment command for AoPS.
- Use an existing access-controlled runtime bucket for Legion's controller database and raw sessions, which can include credentials. The default is the HF Jobs staging bucket `<namespace>/jobs-artifacts`. If you have no staging bucket yet, set `LEGION_STATE_BUCKET` to the full ID of a restricted bucket you control. The setup checks its visibility before deployment.

Build the controller and worker wheel from the installed Legion client’s commit so their tool bundles match. To upgrade, run `uv lock --upgrade-package legion`, run `uv sync --locked` again and redeploy.

The commands below use your personal account after login. No namespace settings are needed. To deploy for an organization, replace the `owner` lookup with `owner=my-org` so the deployment uses `deploy-job.sh --namespace my-org`. Pass the same `--namespace my-org` to generation and evaluation. In those jobs, bare dataset, model and bucket names inherit this owner. An explicit ID such as `other-org/tasks` keeps its own owner. When publishing training conversations, pass `--dataset my-org/smol-swarm-sft` to `data/to_messages.py` so the organization’s training job can find them.

```bash
source .venv/bin/activate
owner=$(python -c 'from smol_swarm import namespace; print(namespace())')
export LEGION_TOKEN="$(openssl rand -hex 24)"
LEGION_STATE_BUCKET=$(python -c 'from smol_swarm.jobs import runtime_bucket; import sys; print(runtime_bucket(sys.argv[1]))' "$owner")
export LEGION_STATE_BUCKET
python -c 'import sys; from huggingface_hub import create_bucket; create_bucket(sys.argv[1], visibility="public", exist_ok=True)' "$owner/legion"
legion_commit=$(uv run --locked python -c '
import json
from importlib.metadata import distribution
source = json.loads(distribution("legion").read_text("direct_url.json"))
print(source["vcs_info"]["commit_id"])
')
[ -d runs/legion ] && git -C runs/legion fetch -q origin || git clone https://github.com/huggingface/legion.git runs/legion
git -C runs/legion checkout --detach "$legion_commit"
export LEGION_WHEEL_URL="$(runs/legion/scripts/publish-wheel.sh "hf://buckets/$owner/legion/dist")"
group="smol-$(openssl rand -hex 6)"
HF_TOKEN="$(python -c 'from huggingface_hub import get_token; print(get_token() or "")')" \
  runs/legion/scripts/deploy-job.sh "$LEGION_WHEEL_URL" --group "$group" --namespace "$owner" \
  --state-url "hf://buckets/$LEGION_STATE_BUCKET/controller/$group" \
  --secret HF_INFERENCE_TOKEN
```

**Use one controller per simultaneous run.** Legion reserves role names such as `agent` across a controller. Sequential cells can reuse it. For concurrent runs, deploy in separate shells with distinct groups, state paths and tokens. Export each printed `LEGION_URL` in its own shell and retain the corresponding `LEGION_TOKEN` securely. The runner locks the controller locally through teardown and refuses a controller with registered swarms. Launches on different hosts need separate controllers even when both appear idle.

The controller and workers run on HF Jobs. Local Python commands coordinate runs, process exports and submit training. The controller defaults to a 48-hour lifetime. Check the [deployment guide](https://github.com/huggingface/legion/blob/main/docs/deploy-job.md) before renewing it. Cancel the controller Job when finished. The deployment script's `--down` option also deletes controller state.

Each team deploys a unique **public board Space** because isolated agents must reach it without the owner's credentials. Use only problems suitable for this setting. The board service manages its own protected authentication snapshots. After swarm teardown the runner checks the replica ID and removes the temporary Space and its snapshot bucket, including on errors. If a Job fails or cleanup warns, check the printed Space ID and remove leftover resources once the workers have stopped. The runner tears down its swarm and model server after export, leaving the shared controller up.

## Generate

Copy [team.yaml](generate/team.yaml) and [team.md](generate/team.md) to `runs/`. Point `task.repo` at an existing Harbor task dataset. Leave `task.revision` at `main` to use the default branch. Edit the prompts, `model`, `inference.revision`, serving arguments, tool parser, `agents.count` and worker capacity for your model. Set `bucket_id` to a bare name such as `smol-swarm-traces`, an ID such as `my-org/smol-swarm-traces` or the corresponding `hf://buckets/my-org/smol-swarm-traces` URL. The runner accepts fixed Legion teams on HF Jobs with HF Sandbox tasks. Each task runs independently.

Put one task selector per line in `tasks.txt`, or use JSONL rows such as `{"task":"build-package"}`. Supply task names from the training split. The runner replaces `task.selector` for each task. Override the dataset and revision together with `--repo OWNER/DATASET --revision main`. This path reads existing tasks without uploading a task dataset.

```bash
uv run python data/generate/run.py --team runs/team.yaml --tasks tasks.txt --dry-run
uv run python data/generate/run.py --team runs/team.yaml --tasks tasks.txt
uv run python data/grade.py runs/traces --output runs/graded.jsonl
uv run python data/filter/clean_collab.py runs/graded.jsonl --output runs/clean.jsonl \
  --model Qwen/Qwen3.5-9B --model-revision main
uv run python data/to_messages.py runs/clean.jsonl --output runs/chat.jsonl \
  --push --dataset my-swarm-sft --config verified
```

Set `--model` and `--model-revision` to match your training tokenizer. Match `--max-length` to your training recipe. Use a fresh run directory for each configuration. The conversion step supports text trajectories from Pi and a TRL-compatible chat template with assistant masks.

### SmolSwarm-9B answer-file example

Before generating traces, verify that your training prompts do not overlap the held-out tasks in [aops-math-bench](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench) or [SmallMath](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath). Compare problem text as well as IDs, including reformatted or paraphrased problems.

If you have access to the private [HuggingFaceSwarms/FineSwarms-Math](https://huggingface.co/datasets/HuggingFaceSwarms/FineSwarms-Math) dataset, you can skip generation and use its `train` split without specifying a configuration. The [worked example](../README.md#worked-example--smolswarm-9b) shows how to preview the training job.

Start with the [quickstart commands](../README.md#1-generate-training-conversations). Each JSONL row contains a unique lowercase `task` slug (letters, digits and hyphens, starting with a letter, at most 31 characters), a `problem` string and a `reference` answer. Keep evaluation tasks separate. Choose fresh output paths for each run.

`generate/run.py` writes Harbor tasks to your public `smol-swarm-tasks` dataset. References are public on the Hub and mounted only in the verifier environment during a Trial. The sandbox uses the public [image digest](../evaluation/benchmarks.yaml) embedded in the benchmark tasks. The runner reads tasks from `main` and expands [sweep.yaml](generate/sweep.yaml) once per problem. Wait until generation finishes before replacing those tasks. The Legion sweep scheduler requires Slurm, so the runner submits each cell through `legion launch` on HF Jobs, one at a time. The [team](generate/team.yaml) shares a message board and uses four Qwen agents. For `--problems`, the default sweep sets the same loop and final prompts as the two math evaluation specs. Existing Harbor tasks and explicit `--team` files keep their own prompts.

### Exports and recovery

By default the runner publishes redacted Harbor exports to `hf://buckets/<namespace>/smol-swarm-traces/exports/<dataset-commit>/<task>` and saves a copy in `runs/traces/<task>`. The runner uses the upload ID for new problems and looks up the dataset commit once for existing tasks. Offline previews show the requested branch or tag instead. New trace and evaluation buckets are public. They include `cell.json` with the team configuration and turn limit. Use secret names only and keep credentials out of your YAML and prompts. Existing repositories and buckets retain their visibility. Generation retains every export with a Trial for each agent, so healthy teammates remain available for grading after a timeout. A failed sync leaves the validated export on disk for another upload. Generation continues after individual failures and reports failed task IDs at exit. Rerun with the same problems and output directory to skip tasks with a local `cell.json` or previously exported `index.jsonl`. Pick a fresh directory when changing the input data. To restore an export, use `hf buckets sync` with its printed bucket prefix and a fresh local directory.

## Grade and filter

1. `grade.py` reads each export's `index.jsonl` and latest ATIF trajectory per agent. By default `--grader harbor` accepts a finite verifier reward of at least 1. Use a positive `--min-reward` for partial credit. Trials without a finite reward count as incorrect. Tasks that produce code or files need no separate answer string. Team correctness follows the selector, with strict majority as fallback.
2. `filter/clean_collab.py` rejects failed Trials, missing problems or answers in answer mode, malformed messages or tool pairs, missing dialogue, unfinished user turns, redacted content and three repeated assistant responses. A Trial fails on an agent exception or an unsuccessful agent outcome. A teammate’s failure alone leaves the Trial eligible. It keeps a correct agent with at least one successful board read, post or wait through Bash, even if the team answer was wrong. `grade.py` records `team_correct`, but this filter does not use it; the published FineSwarms-Math dataset also required team correctness, so rerunning the filter keeps more transcripts. Use `--allow-no-board` for teams with other collaboration tools. The filter uses the same prefix-preserving TRL template resolution as SFT, requires a nonempty assistant mask and defaults to at most 131,072 templated tokens.
3. `to_messages.py` pairs tool calls and responses by ID. The training split contains `messages` and `tools`. Conversion and filtering use the same system prompt, tool schemas and tokenizer training template. Empty splits stop before publication. Use `--push` to publish a public dataset under your account. By default, `to_messages.py` publishes to `smol-swarm-sft` using the default configuration. Use `--dataset NAME` to change the dataset and `--config CONFIG` to name a configuration. To publish to an organization, pass `--dataset my-org/smol-swarm-sft`. This command chooses the dataset owner independently of the generation job. Inspect samples and data rights before uploading.

### Reference answers

For answer-file grading, supply a reference for every task in the export. Passing `--reference problems.jsonl` (alias `--problems`) selects `--grader answer`. It uses the task IDs, problems and references from the example format. It checks exact equality after normalizing math wrappers, punctuation, thousands separators and spacing, then checks bounded numeric expressions with SymPy. It preserves spaces between digits.

Use `--judge MODEL_ID` for remaining mismatches. Grading first sends a short probe to the judge. A failed probe, including HTTP 400 for an unsupported model, stops the run before any grades are replaced. A successful run prints the total `judge_failed` count. After transient retries, unsuccessful or ambiguous calls set `judge_failed` and score zero. Answers over 8,192 characters and row errors such as HTTP 400 or 413 also set `judge_failed`. HTTP 401, 402, 403 and 404 stop grading immediately. Only a completed run replaces the output, using an atomic rename.

The optional chat judge sends the problem, submitted answer and reference to the selected inference provider. Omit it for offline grading.

## Conversation context

The leading ATIF system message, trajectory metadata or matching Pi session supplies the prompt. When absent, [pi.json](../smol_swarm/pi.json) provides the default prompt and built-in schemas from [Pi 1.5.0](https://github.com/earendil-works/pi/tree/v1.5.0) under its [MIT license](../smol_swarm/pi.LICENSE). The snapshot uses `createCodingToolDefinitions("/app")` and `buildSystemPrompt` with the tools’ snippets and guidelines. The exported `cell.json` supplies Harbor’s `limits.agent_max_turns`. For standalone exports without this marker, the fallback is the generation team YAML. The turn budget is appended once to recovered and fallback prompts. Only `read`, `bash`, `edit` and `write` are native Pi tools. When the export supplies tool definitions, those names determine which calls are allowed. Agents use the board through `legion-tool` inside Bash, preserving the original command arguments. Pi notices become user context and compaction and branch summaries are excluded from assistant targets.

Filtering and conversion validate the original calls against the declared JSON schemas. A single undeclared tool, missing required argument, unexpected argument or wrong JSON type disqualifies the whole conversation. Where the schema lists properties, extra arguments are rejected by default unless the schema permits them. For example, Bash requires a numeric `timeout`. A recorded `"timeout": "30"` fails even if Pi coerced the string to a number and ran the command. This keeps malformed calls out of the SFT targets.
