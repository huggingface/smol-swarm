# SmolSwarm

Train a math policy from collaborating agents, then measure how collaboration changes accuracy, token use and latency. [Legion](https://github.com/huggingface/legion/tree/e232b7eee4de9c858996434170a9b838b2e5a8a2) runs agents in HF Sandboxes and serves the model on HF Jobs. TRL fine-tunes [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) on an eight-GPU Job. Datasets, checkpoints and Bucket exports default to the account that owns `HF_TOKEN`. Set `HF_NAMESPACE` to override it.

![Training and evaluation workflow](assets/pipeline.svg)

## Quickstart

Use Linux, Git and [uv](https://docs.astral.sh/uv/). From the repository root, preview all three stages locally without credentials or billable work.

```bash
uv sync --locked
make dry-run
```

Live runs incur charges and publish datasets (including reference answers), redacted trace and evaluation exports, model checkpoints and Trackio metrics by default. Use only inputs you can share publicly. Follow the [controller setup](data/README.md#deploy-a-controller) first. Use a small sample to check your quota and costs. A full suite runs three swarms per task per checkpoint.

### 1. Generate training conversations

Prepare your own training problems and references using the [data guide](data/README.md). For a first run, put a single example in `problems.jsonl`.

```bash
echo '{"task":"train-001","problem":"Find the least positive integer divisible by 8 and 12.","reference":"24"}' > problems.jsonl
uv run python data/generate/run.py --problems problems.jsonl
uv run python data/grade.py runs/traces --problems problems.jsonl --output runs/graded.jsonl
uv run python data/filter/clean_collab.py runs/graded.jsonl --output runs/clean.jsonl
uv run python data/filter/decontaminate.py runs/clean.jsonl --output runs/kept.jsonl
uv run python data/to_messages.py runs/kept.jsonl --output runs/chat.jsonl --push
```

Check how many examples survived and collect enough data for training. A single problem may yield no usable traces.

### 2. Train SmolSwarm-9B

```bash
source .venv/bin/activate
recipes/launch_sft.sh --dry-run
recipes/launch_sft.sh
```

The launcher stages only the committed training files from `HEAD` in an HF Jobs volume. Set `GIT_REVISION` to choose another local Git revision, or pass `--dataset-revision` with a Hub dataset commit. The default Job uses `h200x8` for up to 48 hours and pushes a public `SmolSwarm-9B-SFT` model. Keep the process count at eight when overriding `FLAVOR`.

The [SmolSwarm-9B SFT recipe](recipes/SmolSwarm-9B/sft/config_sft.yaml) trains for three epochs with bf16, SDPA, Liger SwiGLU, cosine decay from 1e-5 after 3% warmup, seed 42 and Trackio logging. Eight ranks × one sequence × four accumulation steps gives a global batch of 32. [FSDP2](recipes/accelerate_configs/fsdp2.yaml) shards each decoder layer across all GPUs and checkpoints activations. TRL supervises assistant tokens only, with no packing and a maximum length of 131,072.

Kernel selection can restore Transformers’ RMSNorm implementation after Liger patches it. The locked `kernels` package loads Transformers’ FLA and causal-conv1d training kernels from the Hub. The package lock pins the loader. Kernel code resolves at startup from the FLA v3 and Mamba-SSM v7 branches. Rank zero logs the loaded Hub repositories and commit revisions. Training stops before the first GPU step if either kernel is missing on any of the 24 linear attention layers. To use another compatible model, pass both `--model` and `--model-revision` to the launcher.

The Job saves one final model with its tokenizer and vision processors. There are no intermediate recovery checkpoints. FSDP2 can gather fp32 parameters even with bf16 compute, so allow about 36 GB for the final weights plus space for the model cache and training data.

Trackio publishes training metrics to the public `${HF_NAMESPACE}/smol-swarms-experiments` Space. The supervised recipe uses `project: sft`. The [AGRPO recipe](recipes/SmolSwarm-9B/rl/README.md) reserves `project: rl` on the same Space.

### 3. Evaluate

Start with one problem on each benchmark. See the [evaluation guide](evaluation/README.md) for the complete suite and figures.

```bash
uv run python scripts/run_eval_suite.py --limit 1
export HF_NAMESPACE="${HF_NAMESPACE:-$(uv run python -c 'from huggingface_hub import whoami; print(whoami()["name"])')}"
model="$HF_NAMESPACE/SmolSwarm-9B-SFT"
revision=$(uv run python -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$model")
uv run python scripts/run_eval_suite.py --label sft --model "$model" --revision "$revision" --limit 1
```

| Benchmark | Tasks | Grading |
| --- | ---: | --- |
| [AoPS Math](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench/tree/0cd05e07eaa989a2ea4646ca3683d42977790309) | 400 | 200 numeric and 200 structured, with an HF router judge for structured fallback |
| [SmallMath](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/8b3dbdfcee4ab4ac5ae27e3c82086e68307c44a2) | 600 | Exact integers across six difficulty levels |

SmallMath derives from [MathArena](https://huggingface.co/datasets/MathArena/smallmath) under CC-BY-NC-SA-4.0. Respect each dataset's terms. The [Apache 2.0 license](LICENSE) covers this project's code.

## Development and citation

Run `make style` to format changes and `make quality test` to run the checks. Cite this software using [CITATION.cff](CITATION.cff) and include the Git revision, model and benchmark revisions in experimental reports.
