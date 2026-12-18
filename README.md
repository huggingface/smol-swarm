# SmolSwarm

Train and evaluate your own multi-agent swarm on Hugging Face. Start with a Harbor task dataset and a model that can use tools. Most agent swarms brute-force accuracy by adding more agents; with simple SFT on a 9B model, 4 agents trained to collaborate match 16 untrained ones at a fraction of the inference cost.

1. **Collect demonstrations.** [Legion](https://github.com/huggingface/legion) runs the base model as a swarm in HF Sandboxes. Grade each agent with the task verifier, filter collaborative traces and publish training conversations.
2. **Self-distill the swarm.** Fine-tune the same base model with TRL on HF Jobs. Publish the checkpoint to the Hub and track training in Trackio.
3. **Evaluate on held-out tasks.** Use Legion to compare the base and trained checkpoints as teams, independent agents and serial agents.

The included **[SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B)** example uses four [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/main) agents and two math benchmarks, AoPS Math and SmallMath. The task, model and training settings live in YAML.

![SmolSwarm method: collect swarm traces with the base model, filter them, self-distill the same base model, and evaluate on held-out tasks](assets/method.svg)

## Quickstart

Use Linux, Git and [uv](https://docs.astral.sh/uv/). From the repository root, preview all three stages locally without credentials or billable work.

```bash
uv sync --locked
make dry-run
```

For live runs, sign in once and use the [controller setup](data/README.md#deploy-a-controller) for generation and evaluation.

```bash
source .venv/bin/activate
hf auth login
```

After login, bare Hub names such as `smol-swarm-sft` use your personal account with no extra flags or environment variables. To publish just one target to an organization, use its full ID, for example `--dataset my-org/smol-swarm-sft` with `data/to_messages.py` or `hub_model_id: my-org/SmolSwarm-9B-SFT` in the training recipe.

To run HF Jobs under an organization, pass `--namespace my-org` to `recipes/launch_sft.sh`, `data/generate/run.py` or `scripts/run_eval_suite.py`. Generation and evaluation must match the Legion controller deployed with `deploy-job.sh --namespace my-org`. Bare names inherit the job namespace. An explicit ID such as `other-org/dataset` always keeps its owner. Offline previews use `your-username` unless you specify a namespace.

Live runs incur charges and publish datasets (including reference answers), redacted trace and evaluation exports, model checkpoints and Trackio metrics by default. Use only inputs you can share publicly. Use a small sample to check your quota and costs. A full suite runs three swarms per task per checkpoint.

## Use your own tasks and model

- Copy the [generation team](data/generate/team.yaml) together with its [team.md](data/generate/team.md), which the YAML loads by relative path. Set `task.repo` to your Harbor dataset. The team reads from `main` by default. Set `model`, `inference.revision`, the serving parameters and team size. [Generate from a task list](data/README.md#generate), grade the recorded rewards and filter with the same tokenizer used for training.
- Copy [the SFT config](recipes/SmolSwarm-9B/sft/config.yaml) to `recipes/YourModel/sft/config.yaml`. Set `model_name_or_path`, `model_init_kwargs.revision`, the EOS token, context length, output paths and Hub ID. Disable `use_kernels` for unsupported models and set `attn_implementation: sdpa` where FlashAttention 4 is unsupported. Copy [the Accelerate config](recipes/accelerate_configs/fsdp2.yaml) and set the decoder layer class and GPU count for your model. Pass both paths to the launcher.
- Add your held-out dataset and team spec to [benchmarks.yaml](evaluation/benchmarks.yaml). Use the [evaluation guide](evaluation/README.md) to run both checkpoints on the same tasks.

Use the dataset you published with `to_messages.py` in the [data guide](data/README.md#generate). If you named a configuration with `--config`, pass that name to `--dataset-config` when training. To override the recipe’s model for one run, pass `--model` and `--model-revision` together.

```bash
recipes/launch_sft.sh --dry-run \
  --config recipes/YourModel/sft/config.yaml \
  --accelerate-config recipes/YourModel/fsdp2.yaml \
  --dataset my-swarm-sft --dataset-config verified
```

The launcher stages committed training code from `HEAD` or `GIT_REVISION` and copies any explicitly selected local YAML files. Keep secrets out of these files. Set `FLAVOR` to match the Accelerate process count. The training dataset revision defaults to `main`. Pass `--dataset-revision` to use another branch or tag. Remove `--dry-run` to submit.

For an uncommitted or external Jinja template, pass `--chat-template path/to/custom.jinja` to the launcher. It copies the file into the Job and overrides `chat_template_path` for this run. Otherwise, use `chat_template_path` for a Hub model ID or a committed template under `recipes/`. If TRL cannot preserve prefixes, training warns and tries the tokenizer’s own template. Assistant-only loss requires generation markers.

## Worked example · SmolSwarm-9B

With access to the private [HuggingFaceSwarms/FineSwarms-Math](https://huggingface.co/datasets/HuggingFaceSwarms/FineSwarms-Math) dataset, you can skip trace generation and train directly on its `train` split. The training script decodes the stored JSON conversations. This example uses the dataset’s `main` branch. Remove `--dry-run` to submit after checking your publication permissions.

```bash
recipes/launch_sft.sh --dry-run \
  --dataset HuggingFaceSwarms/FineSwarms-Math
```

### 1. Generate training conversations

Before generating traces, verify that your training prompts do not overlap the held-out tasks in [aops-math-bench](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench) or [SmallMath](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath). Compare problem text as well as IDs, including reformatted or paraphrased problems.

Prepare your own training problems and references using the [data guide](data/README.md). For a first run, put a single example in `problems.jsonl`.

```bash
echo '{"task":"train-001","problem":"Find the least positive integer divisible by 8 and 12.","reference":"24"}' > problems.jsonl
uv run python data/generate/run.py --problems problems.jsonl
uv run python data/grade.py runs/traces --reference problems.jsonl --output runs/graded.jsonl
uv run python data/filter/clean_collab.py runs/graded.jsonl --output runs/clean.jsonl
uv run python data/to_messages.py runs/clean.jsonl --output runs/chat.jsonl --push
```

Check how many examples survived and collect enough data for training. A single problem may yield no usable traces.

### 2. Train SmolSwarm-9B

The [SFT recipe](recipes/SmolSwarm-9B/sft/config.yaml) fine-tunes Qwen3.5-9B on your `smol-swarm-sft` dataset and publishes `SmolSwarm-9B-SFT` to your account.

```bash
recipes/launch_sft.sh --dry-run
recipes/launch_sft.sh
```

The default Job runs on eight H200s (a 3-epoch run takes roughly 2–3 hours, or ~13 B300 GPU-hours; the 48-hour Job timeout is just a safety ceiling). [FSDP2](recipes/accelerate_configs/fsdp2.yaml) shards the model and checkpoints activations. TRL trains on assistant tokens for three epochs with bf16, a global batch of 32 and a maximum length of 131,072 tokens.

H200s use [FlashAttention 4](https://huggingface.co/kernels/kernels-community/flash-attn4). On RTX PRO 6000, set `attn_implementation: sdpa` under `model_init_kwargs`. For four GPUs, set `num_processes: 4` in the Accelerate config and `gradient_accumulation_steps: 8` in the recipe to keep the same global batch. The launcher ships committed files from `HEAD`, so pass edited configs with `--config` and `--accelerate-config` (or commit them first); uncommitted edits to the default files are ignored.

For a single GPU, the launcher still defaults to the 8-process FSDP2 config and the repo ships no single-GPU one, so pass your own with `--accelerate-config` and set `FLAVOR=h200`. Reduce `max_length` (for example, to 4,096) and set `activation_checkpointing: true`. If using the older `gradient_checkpointing: true` alias, remove `activation_checkpointing` from the recipe because it takes precedence.

The Job saves one final model with its tokenizer and vision processors. Training and the saved checkpoint use TRL’s prefix-preserving chat template unless you set `chat_template_path` in the SFT config. There are no intermediate recovery checkpoints. FSDP2 can gather fp32 parameters even with bf16 compute, so allow about 36 GB for the final weights plus space for the model cache and training data.

Trackio publishes training metrics to the public `smol-swarms-experiments` Space in the same namespace. The supervised recipe uses `project: sft`.

### 3. Evaluate

Compare the base model and your trained checkpoint on one SmallMath problem. The SFT run uses the `main` branch of `SmolSwarm-9B-SFT` in your namespace. Both runs upload their exports to your `smol-swarm-evals` bucket and keep local copies for plotting.

```bash
uv run python scripts/run_eval_suite.py --benchmark smallmath --limit 1
uv run python scripts/run_eval_suite.py --benchmark smallmath --label sft --limit 1
uv run python scripts/plot_results.py --benchmark smallmath --sft exports/smallmath/sft --output outputs/comparison.png
```

Omit `--benchmark smallmath` to include AoPS Math after [configuring its judge](evaluation/README.md#aops-structured-judge). See the [evaluation guide](evaluation/README.md) for the complete suite and figures.

| Benchmark | Tasks | Grading |
| --- | ---: | --- |
| [AoPS Math](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench) | 400 | 200 numeric and 200 structured, with an HF router judge for structured fallback |
| [SmallMath](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath) | 600 | Exact integers across six difficulty levels |

SmallMath derives from [MathArena](https://huggingface.co/datasets/MathArena/smallmath) under CC-BY-NC-SA-4.0. Respect each dataset's terms. The [Apache 2.0 license](LICENSE) covers this project's code.

## Development

Run `make style` to format changes and `make quality test` to run the checks.

## Citation

Cite this software using [CITATION.cff](CITATION.cff) and include the Git revision, model and benchmark revisions in experimental reports.

```bibtex
@misc{benallal2026smolswarm,
  title  = {{SmolSwarm}},
  author = {Loubna {Ben Allal} and Lewis Tunstall and Edward Beeching and
            Carlos Miguel Patiño and Amine Dirhoussi and Leandro von Werra},
  year   = {2026},
  url    = {https://github.com/huggingface/smol-swarm}
}
```
