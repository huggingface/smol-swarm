# Evaluate the base and trained policies

Use the [HF Jobs controller setup](../data/README.md#deploy-a-controller) and the locked [Legion revision](https://github.com/huggingface/legion/tree/e232b7eee4de9c858996434170a9b838b2e5a8a2). [benchmarks.yaml](benchmarks.yaml) pins both datasets, the public sandbox image and the base model. Each [spec](specs/) uses reasoning off, temperature 1.0, top-p 1.0, top-k 40 and 262,144 context tokens. No local model server is required.

## Protocol

1. Run Team@4 with a message board, then parallel@4 with four independent agents. Both use a model selector. The workers receive 49,152 output tokens plus a 2,048-token final turn. Legion reports Team@4 as the mean cooperating agent accuracy. Parallel Trials provide S1, Vote@4, Pass@4 and Select@4.
2. For each task and checkpoint, read the corresponding Team@4 output count from Legion's export. Use Legion's matching rule for serial solo S4, reserving 2,048 tokens for the final round with at least one regular token. After a timeout, the runner uses the cohort’s recorded output total when available. If there is no measured team budget, it skips that task’s serial run and records it as unmatched in the plot data. A serial agent can stop early, including at the 90-minute limit. Each serial export records the realised serial and team counts and their ratio in `budget.json`. The runner warns when they differ by more than 10%.

The runner launches one swarm at a time. Each cell starts a GPU Job, so begin with `--limit 1`. AoPS structured verification needs the three judge variables from setup. Use the same judge for both checkpoints. An HF router judge can score differently from the benchmark's default judge.

```bash
uv run python scripts/run_eval_suite.py --dry-run
uv run python scripts/run_eval_suite.py --benchmark smallmath --resume
export HF_NAMESPACE="${HF_NAMESPACE:-$(uv run python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"
model="$HF_NAMESPACE/SmolSwarm-9B-SFT"
revision=$(uv run python -c 'import sys; from huggingface_hub import model_info; print(model_info(sys.argv[1]).sha)' "$model")
uv run python scripts/run_eval_suite.py --benchmark smallmath --label sft --model "$model" --revision "$revision" --resume
```

Omit `--benchmark` for both datasets. The local layout is `exports/<benchmark>/<label>/<task>/<mode>/`, mirrored by default to a public bucket under `hf://buckets/${HF_NAMESPACE}/smol-swarm-evals`. The runner checks for a Trial per agent and validates each arm before syncing and writing a local `cell.json` marker. Missing Trials or a broken export stop the run. Resume checks the configuration and evidence, quarantines incomplete exports under `.partial-*` and retries them. After a failed sync it uploads the staged export again without rerunning the agents. Plotting skips these directories. Use a fresh output directory and archive previous bucket exports before changing checkpoints under a label.

Each team creates an isolated public board Space with a protected snapshot bucket. A full pass creates 1,000 boards per checkpoint, one at a time. The runner removes the corresponding board and verified replica during teardown, even on a failed launch or export. Check for leftover resources after an interrupted run or a cleanup warning.

## Scored failures

A complete cohort stays in the evaluation when a vote is unscorable or an agent reaches its deadline. Other failures, including a lost worker or an environment timeout alongside an agent timeout, invalidate the export. Resume never redraws these attempts. See the per-task `outcome` in `summary.json` and the plot CSV.

- `no_answer` gives Vote@4 zero accuracy and the same cost as Pass@4 when no canonical answers exist.
- `contradictory_vote` preserves a null vote score when identical answers received conflicting grades.
- `unextractable_vote` marks a null vote when a correct Trial lacks a canonical answer.
- `timeout` requires an `AgentTimeoutError` on every expired Trial and grades on all other Trials. Each agent gets credit for a recorded reward of at least one. A missing timeout reward scores zero. Team and S1 average the agents' scores, Pass credits any success, Vote uses Legion's plurality rule and Select uses the recorded choice. Serial uses its own Trial. Timeout costs use the recorded cohort output once per arm, divided by team size for S1.

Accuracy includes every task. Missing scores and unmatched serial attempts count as zero, giving a lower bound. For each of output tokens and latency, means use only tasks measured in every arm and both checkpoints when comparing runs. The CSV records each arm's `tokens_measured` and `minutes_measured` counts, per-task `tokens_included` and `minutes_included` flags and the checkpoint's `unmatched_count`.

## Plot

```bash
uv run python scripts/plot_results.py exports/smallmath/base --title "SmallMath · Qwen3.5-9B" --output outputs/budget.png
bucket="hf://buckets/$HF_NAMESPACE/smol-swarm-evals/smallmath"
uv run python scripts/plot_results.py "$bucket/base" --sft "$bucket/sft" --title "SmallMath · Qwen3.5-9B and SmolSwarm-9B" --output outputs/comparison.png
```

Each input is a single checkpoint's root of Legion `summary.json` files or a previously written CSV. Plots require aligned tasks and common replay rates. Error bars show 95% task bootstrap intervals from 2,000 resamples. The two-panel figure shows observed four-agent points and S1, with the top axis in units of mean S1 output. The three-panel figure compares accuracy, output tokens and derived minutes. Both save their per-task data alongside the PNG.

[Legion derives latency](https://github.com/huggingface/legion/blob/e232b7eee4de9c858996434170a9b838b2e5a8a2/docs/results.md) by replaying token usage and message dependencies at configured rates. These estimates exclude queue time and Job startup. Select@4 includes selector overhead.
