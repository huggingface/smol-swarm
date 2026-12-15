# SmolSwarm

Train and evaluate your own multi-agent swarm on Hugging Face. Start with a Harbor task dataset and a model that can use tools.

1. **Collect demonstrations.** [Legion](https://github.com/huggingface/legion/tree/e232b7eee4de9c858996434170a9b838b2e5a8a2) runs the base model as a team in HF Sandboxes. Grade each agent with the task verifier, filter collaborative traces and publish training conversations.
2. **Distill the swarm.** Fine-tune the same base model with TRL and FSDP2 on HF Jobs. Publish the checkpoint to the Hub and track training in Trackio.
3. **Evaluate on held-out tasks.** Use Legion to compare the base and trained checkpoints as teams, independent agents and serial agents. Plot accuracy, output tokens and latency.

The included **SmolSwarm-9B** example uses four [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/main) agents and two math benchmarks, AoPS Math and SmallMath. The task, model and training settings live in YAML.

![Training and evaluation workflow](assets/pipeline.svg)

## Quickstart

Use Linux, Git and [uv](https://docs.astral.sh/uv/). From the repository root, preview all three stages locally without credentials or billable work.

```bash
uv sync --locked
make dry-run
```

Writes default to the account that owns `HF_TOKEN`. Set `HF_NAMESPACE` to override it. Live runs incur charges and publish datasets (including reference answers), redacted trace and evaluation exports, model checkpoints and Trackio metrics by default. Use only inputs you can share publicly. Follow the [controller setup](data/README.md#deploy-a-controller) first. Use a small sample to check your quota and costs. A full suite runs three swarms per task per checkpoint.

## Use your own tasks and model

- Copy the [generation team](data/generate/team.yaml). Set `task.repo` and `task.revision` to your Harbor dataset and commit. Set `model`, `inference.revision`, the serving parameters and team size. [Generate from a task list](data/README.md#generate), grade the recorded rewards and filter with the same tokenizer used for training.
- Copy [the SFT config](recipes/SmolSwarm-9B/sft/config_sft.yaml) to `recipes/YourModel/sft/config_sft.yaml`. Set the model revision, EOS token, context length, output paths and Hub ID. Check kernel support and disable `use_kernels` or `use_liger_kernel` for unsupported models. Copy [the Accelerate config](recipes/accelerate_configs/fsdp2.yaml) and set the decoder layer class and GPU count for your model. Pass both paths to the launcher.
- Add your held-out dataset and team spec to [benchmarks.yaml](evaluation/benchmarks.yaml). Use the [evaluation guide](evaluation/README.md) to run both checkpoints on the same tasks.

Set `MODEL` to your base model ID. The example uses `main` unless you set `REVISION` to a specific Hub revision. Use the dataset name and config you published with `to_messages.py` in the [data guide](data/README.md#generate). Preview the training Job from the repository root.

```bash
recipes/launch_sft.sh --dry-run \
  --config recipes/YourModel/sft/config_sft.yaml \
  --accelerate-config recipes/YourModel/fsdp2.yaml \
  --dataset "$HF_NAMESPACE/my-swarm-sft" --dataset-config verified \
  --model "$MODEL" --model-revision "${REVISION:-main}"
```

The launcher stages committed training code from `HEAD` or `GIT_REVISION` and copies any explicitly selected local YAML files. Keep secrets out of these files. Set `FLAVOR` to match the Accelerate process count and pass `--dataset-revision` to pin the Hub training split. Remove `--dry-run` to submit.

For an uncommitted or external Jinja template, pass `--chat-template path/to/custom.jinja` to the launcher. It copies the file into the Job and overrides `chat_template_path` for this run. Otherwise, use `chat_template_path` for a Hub model ID or a committed template under `recipes/`. If TRL cannot preserve prefixes, training warns and tries the tokenizer’s own template. Assistant-only loss requires generation markers.

## Worked example · SmolSwarm-9B

With access to the private [HuggingFaceSwarms/aops-math-sft](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-sft/tree/cc72e5740b132ba67fc32cb530c8aae6e349b926) dataset, you can skip trace generation and train directly on the pre-built `clean_relaxed_collab` configuration. The training script decodes the stored JSON conversations. This preview pins the dataset revision. Remove `--dry-run` to submit after checking your publication permissions.

```bash
recipes/launch_sft.sh --dry-run \
  --dataset HuggingFaceSwarms/aops-math-sft --dataset-config clean_relaxed_collab \
  --dataset-revision cc72e5740b132ba67fc32cb530c8aae6e349b926
```

### 1. Generate training conversations

Before generating traces, verify that your training prompts do not overlap the held-out tasks in [aops-math-bench@0cd05e07](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench/tree/0cd05e07eaa989a2ea4646ca3683d42977790309) or [SmallMath@8b3dbdfc](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/8b3dbdfcee4ab4ac5ae27e3c82086e68307c44a2). Compare problem text as well as IDs, including reformatted or paraphrased problems.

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

To train on your own generated conversations, use the default dataset settings.

```bash
source .venv/bin/activate
recipes/launch_sft.sh --dry-run
recipes/launch_sft.sh
```

The default Job uses `h200x8` for up to 48 hours and pushes a public `SmolSwarm-9B-SFT` model. When overriding `FLAVOR`, match the Accelerate process count to the number of GPUs. For `rtx-pro-6000x4`, pass a copy of the [Accelerate config](recipes/accelerate_configs/fsdp2.yaml) with `num_processes: 4` via `--accelerate-config` and a copy of the SFT config with `gradient_accumulation_steps: 8` via `--config` to keep a global batch of 32.

The [SmolSwarm-9B SFT recipe](recipes/SmolSwarm-9B/sft/config_sft.yaml) trains for three epochs with bf16, SDPA, Liger SwiGLU, cosine decay from 1e-5 after 3% warmup, seed 42 and Trackio logging. Eight ranks × one sequence × four accumulation steps gives a global batch of 32. [FSDP2](recipes/accelerate_configs/fsdp2.yaml) shards each decoder layer across all GPUs and checkpoints activations. TRL supervises assistant tokens only, with no packing and a maximum length of 131,072.

**Attention backend.** `attn_implementation: sdpa` is the portable default for `h200x*` and `rtx-pro-6000x4`. On SM90–SM100 GPUs, including the H200 (SM90), [`kernels-community/flash-attn4`](https://huggingface.co/kernels/kernels-community/flash-attn4/tree/0a7c546c9f20dc266a33e4615962241581886aa6) is an optional optimization. The single-H200 test used `einops`, `apache-tvm-ffi` and `nvidia-cutlass-dsl[cu13]`. Add these dependencies to the project and commit the updated lockfile before launching with that kernel. Keep SDPA on RTX PRO 6000 (SM120). At `head_dim = 256`, the FlashAttention 4 forward kernel exceeds the per-block shared-memory limit during compilation.

Kernel selection can restore Transformers’ RMSNorm implementation after Liger patches it. The locked `kernels` package loads Transformers’ FLA and causal-conv1d training kernels from the Hub. The package lock pins the loader. Kernel code resolves at startup from the FLA v3 and Mamba-SSM v7 branches. Rank zero logs the loaded Hub repositories and commit revisions. Training stops before the first GPU step if either kernel is missing on any of the 24 linear attention layers. To use another compatible model, pass both `--model` and `--model-revision` to the launcher.

The Job saves one final model with its tokenizer and vision processors. Training and the saved checkpoint use TRL’s prefix-preserving chat template unless you set `chat_template_path` in the SFT config. There are no intermediate recovery checkpoints. FSDP2 can gather fp32 parameters even with bf16 compute, so allow about 36 GB for the final weights plus space for the model cache and training data.

Trackio publishes training metrics to the public `${HF_NAMESPACE}/smol-swarms-experiments` Space. The supervised recipe uses `project: sft`. The [AGRPO recipe](recipes/SmolSwarm-9B/rl/README.md) reserves `project: rl` on the same Space.

### 3. Evaluate

Start with one SmallMath problem. Omit `--benchmark smallmath` to include AoPS Math after configuring its judge. See the [evaluation guide](evaluation/README.md) for the complete suite and figures.

```bash
uv run python scripts/run_eval_suite.py --benchmark smallmath --limit 1
export HF_NAMESPACE="${HF_NAMESPACE:-$(uv run python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"
model="$HF_NAMESPACE/SmolSwarm-9B-SFT"
revision=$(uv run python -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$model")
uv run python scripts/run_eval_suite.py --benchmark smallmath --label sft --model "$model" --revision "$revision" --limit 1
uv run python scripts/plot_results.py --benchmark smallmath --sft exports/smallmath/sft --output outputs/comparison.png
```

| Benchmark | Tasks | Grading |
| --- | ---: | --- |
| [AoPS Math](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench/tree/0cd05e07eaa989a2ea4646ca3683d42977790309) | 400 | 200 numeric and 200 structured, with an HF router judge for structured fallback |
| [SmallMath](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/8b3dbdfcee4ab4ac5ae27e3c82086e68307c44a2) | 600 | Exact integers across six difficulty levels |

SmallMath derives from [MathArena](https://huggingface.co/datasets/MathArena/smallmath) under CC-BY-NC-SA-4.0. Respect each dataset's terms. The [Apache 2.0 license](LICENSE) covers this project's code.

## Development and citation

Run `make style` to format changes and `make quality test` to run the checks. Cite this software using [CITATION.cff](CITATION.cff) and include the Git revision, model and benchmark revisions in experimental reports.
