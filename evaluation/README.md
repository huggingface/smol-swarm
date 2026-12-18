# Evaluate the base and trained policies

After [collecting Harbor traces and grading them](../data/README.md) and [training with TRL and FSDP2](../README.md#use-your-own-tasks-and-model), run the base and trained models on the same held-out tasks. Legion serves each checkpoint on HF Jobs, runs agents in HF Sandboxes and exports evidence for local plots.

## Add a benchmark

Copy a [team spec](specs/) together with the `team.md` it loads by relative path, and edit the task, model, serving configuration, prompts and tool settings. Specify at least two fixed agents with `agents.count` or `agents.roles`, a shared loop and a per-agent output budget. All arms use the shared checkpoint. Remove per-role `model` and `inference` overrides. Each team cell needs an isolated board, so the suite rejects a pre-deployed `resources.message_board.url`. Fit the board team on a single worker or omit the board and its tools for multi-worker teams. Adjust `workers.agents_per_worker` and `inference.max_working` accordingly. Keep final instructions usable by independent agents. For tasks without selectable answers, remove the selector. For artifact-only tasks, set `vote: false` in the benchmark entry to omit Vote@k from scoring, plots and CSVs. Voting defaults to enabled.

Add an entry under `benchmarks` in [benchmarks.yaml](benchmarks.yaml), or pass your own file with `--benchmarks` to both commands. An example for a local manifest follows. Replace the dataset, spec and task names with yours.

```yaml
benchmarks:
  builds:
    title: Package builds
    spec: specs/build.yaml
    repo: build-tasks
    revision: main
    tasks: [build-wheel, build-sdist]
    vote: false
    solo_prompt: Complete the build following the task instructions.
    review_prompt: Verify the build and fix any errors.
```

Spec paths are relative to the manifest. The dataset and revision in the entry override those in the spec. Instead of `tasks`, use `subsets: [all]` for a Hub file named `subsets/all_tasks.jsonl` with a `task` field per row. Optional `count` checks the total. Selectors must be unique. The offline preview uses the first inline task or the spec's sample selector for Hub subsets.

Set top-level `model` and `revision` together to override the spec’s model and inference revision, or omit both. To change checkpoints, pass both `--model` and `--revision`. Keep a separate output directory for each experiment.

```bash
uv run python scripts/run_eval_suite.py --benchmark builds --dry-run
uv run python scripts/run_eval_suite.py --benchmark builds --limit 1
uv run python scripts/run_eval_suite.py --benchmark builds --label sft --model builds-sft --revision main --limit 1
uv run python scripts/plot_results.py --benchmark builds --sft exports/builds/sft --output outputs/builds.png
```

## Protocol

For a team of size *k*, Team@k is the mean accuracy of the cooperating agents. Parallel runs *k* independent agents at the same per-agent budget and reports mean accuracy (S1), any success (Pass@k), plurality voting with fractional credit for ties (Vote@k) and the chosen Trial when a selector is enabled (Select@k).

For each task and checkpoint, the serial solo agent gets the measured Team@k output budget. Legion reserves the final turn's tokens with at least one regular token. After a timeout the runner uses the cohort's recorded output total when available. Without a measured budget it skips the serial run and records it as unmatched. The serial agent can stop early or reach the 90-minute limit. Each `budget.json` records the actual serial and team counts and their ratio. The runner warns when they differ by more than 10%.

## SmolSwarm-9B example

Use the [HF Jobs controller setup](../data/README.md#deploy-a-controller) for [Legion](https://github.com/huggingface/legion). [benchmarks.yaml](benchmarks.yaml) uses `main` for the base model and both datasets. Each [spec](specs/) uses reasoning off, temperature 1.0, top-p 1.0, top-k 40 and 262,144 context tokens. No local model server is required.

The included AoPS Math and SmallMath specs use four agents, a selector, 49,152 output tokens per agent and a 2,048-token final turn.

The SFT checkpoint intentionally ships TRL’s prefix-preserving training template. It retains earlier reasoning blocks across turns for vLLM KV-cache reuse. The upstream Qwen base checkpoint uses its original inference template, which drops earlier reasoning. Comparisons therefore include this difference in how the two models render conversation history.

### AoPS structured judge

For the [AoPS Math Bench](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench) verifier, we recommend [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) through HF Router. Before deploying the controller, load a dedicated token with only Inference Providers access into `HF_JUDGE_TOKEN` using your secret manager. The verifier sandbox receives `JUDGE_API_KEY`, so never use your write-scoped `HF_TOKEN` for it.

```bash
export JUDGE_API_KEY="$HF_JUDGE_TOKEN"
export JUDGE_BASE_URL=https://router.huggingface.co/v1
export JUDGE_MODEL=deepseek-ai/DeepSeek-V4.1-Flash
```

Keep `JUDGE_BASE_URL` exported in the shell where you run `run_eval_suite.py` too: the suite checks it before launching.

In a sample of 250 structured answers requiring a judge, DeepSeek agreed with `gpt-5.6-luna` on 99.6% of the 243 cases with parseable verdicts in both answer orders (Cohen’s κ = 0.96). If DeepSeek is unavailable, set `JUDGE_MODEL` to [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). Use the same judge for both checkpoints.

### Run the suite

After `hf auth login` and [controller setup](../data/README.md#deploy-a-controller), `--label sft` uses the `main` branch of your account’s `SmolSwarm-9B-SFT`. Avoid updating the checkpoint or datasets during a comparison. No namespace settings are needed for your personal account. For a controller deployed with `deploy-job.sh --namespace my-org`, pass `--namespace my-org` to the suite. Bare names use that organization. An explicit ID such as `--model other-org/checkpoint --revision main` keeps its owner. Offline previews use `your-username` for the default account.

The team spec’s `bucket_id` defaults to `smol-swarm-evals`. Set it to `my-org/smol-swarm-evals` to change only the bucket owner. A benchmark’s optional `export` overrides the spec. Use a bucket name or ID for the standard `<benchmark>/<label>` layout, or a URL such as `hf://buckets/my-org/results/custom/path` to write under `custom/path/<label>`.

The runner launches one swarm at a time. Each cell starts a GPU Job, so begin with `--limit 1`.

```bash
uv run python scripts/run_eval_suite.py --dry-run
uv run python scripts/run_eval_suite.py --benchmark smallmath --limit 1 --resume
uv run python scripts/run_eval_suite.py --benchmark smallmath --label sft --limit 1 --resume
```

Drop `--limit 1` and keep `--resume` to run the remaining tasks.

By default, `--resume` follows `main` and cannot detect a checkpoint replaced on that branch.

Omit `--benchmark` for every dataset in the manifest. The local layout is `exports/<benchmark>/<label>/<task>/<mode>/`, mirrored by default to a public bucket under `hf://buckets/<namespace>/smol-swarm-evals`. The runner checks for a Trial per agent and validates each arm before syncing the export, including `cell.json`. Only a successful upload moves the staged directory to its final local path. Missing Trials or a broken export stop the run. Resume checks the configuration and evidence, quarantines incomplete exports under `.partial-*` and retries them. After a failed sync it uploads the staged export again without rerunning the agents. Plotting skips these directories. Use a fresh output directory and archive previous bucket exports before changing checkpoints under a label.

Use a dedicated controller and network group for each concurrent run. The runner holds the local lock for up to ten minutes after requesting deletion while Legion drains the swarm. If deletion takes longer, the runner preserves the export and warns. The next launch refuses a controller with any registered swarm. Check each listed name with `legion status NAME`. Wait for active work to finish. Only if you confirm that a swarm is an abandoned run you own, remove it with `legion stop NAME --delete` and wait for it to disappear before resuming.

Each example team creates an isolated public board Space with a protected snapshot bucket. A full pass over the example benchmarks creates 1,000 boards per checkpoint, one at a time. The runner removes the corresponding board and verified replica during teardown, even on a failed launch or export. Check for leftover resources after an interrupted run or a cleanup warning.

## Scored failures

A complete cohort stays in the evaluation when a vote is unscorable or an agent reaches its deadline. Resume keeps those attempts. Other failures, including a lost worker or an environment timeout alongside an agent timeout, invalidate the export and require a retry. See the per-task `outcome` in `summary.json` and the plot CSV.

- `no_answer` gives Vote@k zero accuracy and the same cost as Pass@k when no canonical answers exist and all Trials were incorrect.
- `contradictory_vote` preserves a null vote score when identical answers received conflicting grades.
- `unextractable_vote` marks a null vote when a correct Trial lacks a canonical answer.
- `timeout` requires an `AgentTimeoutError` on every expired Trial and grades on all other Trials. Each agent gets credit for a recorded reward of at least one. A missing timeout reward scores zero and abstains from voting. A correct Trial without a canonical answer makes the vote unscorable even during a timeout. Team and S1 average the agents' scores, Pass credits any success, Vote uses Legion's plurality rule and Select uses the recorded choice. Serial uses its own Trial. Timeout costs use the recorded cohort output once per arm, divided by team size for S1.

Accuracy includes every task. Missing scores and unmatched serial attempts count as zero, giving a lower bound. For each of output tokens and latency, means use only tasks measured in every arm and both checkpoints when comparing runs. The figure lists the task count for each metric. Plotting stops if either measurement has no common tasks. The CSV records each arm's `tokens_measured` and `minutes_measured` counts, per-task `tokens_included` and `minutes_included` flags and the checkpoint's `unmatched_count`.

## Plot

```bash
uv run python scripts/plot_results.py exports/smallmath/base --title "SmallMath · Qwen3.5-9B" --output outputs/budget.png
uv run python scripts/plot_results.py --benchmark smallmath --sft exports/smallmath/sft --title "SmallMath · Qwen3.5-9B and SmolSwarm-9B" --output outputs/comparison.png
```

Each input is a single checkpoint's root of Legion `summary.json` files or a previously written CSV. Plots require aligned tasks and common replay rates. Error bars show 95% task bootstrap intervals from 2,000 resamples. The two-panel figure shows observed team and independent runs and S1, with the top axis in units of mean S1 output. The three-panel figure compares accuracy, output tokens and derived minutes. Both save their per-task data alongside the PNG.

[Legion derives latency](https://github.com/huggingface/legion/blob/main/docs/results.md) by replaying token usage and message dependencies at configured rates. These estimates exclude queue time and Job startup. Select@k includes selector overhead on complete runs. After timeouts its cost uses the cohort total.
