"""Fine-tune the text policy under Accelerate FSDP2 and publish the model and Trackio metrics."""

import argparse
import json
import logging
import os
from pathlib import Path

import yaml
from datasets import Features, Json, List, Value, load_dataset
from kernels import Mode, get_kernelized_layers, get_loaded_kernels
from transformers import AutoProcessor, AutoTokenizer, TrainerCallback
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template

from smol_swarm import BENCHMARKS, ROOT, namespace

logger = logging.getLogger(__name__)
RECIPE = ROOT / "recipes/SmolSwarm-9B/sft/config_sft.yaml"


def load_config(path, owner):
    values = yaml.safe_load(path.read_text())
    for field in ("hub_model_id", "trackio_space_id"):
        if values.get(field):
            values[field] = values[field].replace("${HF_NAMESPACE}", owner)
    return SFTConfig(**values)


class CheckKernels(TrainerCallback):
    """Check actual per-layer dispatch after FSDP has placed the model on each GPU."""

    def on_train_begin(self, args, state, control, model, **kwargs):
        if (
            args.device.type != "cuda"
            or model.config.get_text_config().model_type != "qwen3_5_text"
        ):
            return
        # FSDP's RAM-efficient loader may initially kernelize on CPU or meta.
        model.set_use_kernels(True, mode=Mode.TRAINING, device_map={"": args.device})
        layers = [
            name for name, layer in model.named_modules() if isinstance(layer, Qwen3_5GatedDeltaNet)
        ]
        expected = model.config.get_text_config().layer_types.count("linear_attention")
        if not layers or len(layers) != expected:
            raise RuntimeError(
                f"Expected {expected} Qwen3.5 Gated DeltaNet layers, found {len(layers)}"
            )
        required = {"chunk_gated_delta_rule", "causal_conv1d_fn"}
        active = get_kernelized_layers(model).funcs
        for name in layers:
            if missing := {key for key in required if (name, key) not in active}:
                raise RuntimeError(f"Missing training kernels in {name}: {sorted(missing)}")
        if state.is_world_process_zero:
            for kernel in get_loaded_kernels():
                if info := kernel.repo_info:
                    print(f"Loaded Hub kernel {info.repo_id}@{info.revision}", flush=True)
            print(
                f"FLA and causal-conv1d training kernels ready on {len(layers)} layers", flush=True
            )


def apply_training_template(tokenizer, config):
    """Keep the prefix-preserving template active beyond TRL dataset preprocessing."""
    if config.chat_template_path is not None:
        return  # SFTTrainer resolves the user's local Jinja file or Hub template.
    try:
        template = get_training_chat_template(tokenizer, require_prefix_preservation=True)
    except (ValueError, TypeError) as error:
        if config.process_index == 0:
            logger.warning(
                "TRL could not resolve a prefix-preserving template. Checking the tokenizer's "
                "own template. Set chat_template_path to supply a training template."
            )
        if not tokenizer.chat_template:
            raise ValueError(
                "No chat template. Set chat_template_path in the SFT config."
            ) from error
        if not config.assistant_only_loss:
            return
        try:
            template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
        except (ValueError, TypeError) as fallback_error:
            raise ValueError(
                "Assistant-only loss requires generation markers. Set chat_template_path "
                "to a template with {% generation %} blocks."
            ) from fallback_error
        if template is not None:
            tokenizer.chat_template = template
        return
    if template is not None:
        tokenizer.chat_template = template
        if config.process_index == 0:
            print("Applied TRL's prefix-preserving training chat template", flush=True)


def decode_conversations(data):
    """Accept JSON-encoded conversation columns as well as native Hub lists."""
    encoded = [key for key in ("messages", "tools") if data.features.get(key) == Value("string")]
    if not encoded:
        return data
    features = Features({**data.features, **{key: List(Json()) for key in encoded}})
    return data.map(
        lambda row: {key: json.loads(row[key]) for key in encoded},
        features=features,
        writer_batch_size=32,
        desc="Decode conversation JSON",
    )


def save_processor(model, revision, output_dir, chat_template):
    """Save the trainer's active template alongside the original vision preprocessors."""
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    processor.chat_template = chat_template
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.chat_template = chat_template
    processor.save_pretrained(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RECIPE)
    parser.add_argument(
        "--chat-template", help="Override chat_template_path with a staged Jinja file"
    )
    parser.add_argument("--dataset", help="Default to the caller's smol-swarm-sft dataset")
    parser.add_argument("--dataset-config", default="clean_relaxed_collab")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--model", default=BENCHMARKS["model"])
    parser.add_argument("--model-revision", help="Required when changing the base model")
    args = parser.parse_args()
    if args.model != BENCHMARKS["model"] and not args.model_revision:
        parser.error("Supply --model-revision for a custom --model")
    owner = namespace()
    config = load_config(args.config, owner)
    if args.chat_template:
        config.chat_template_path = args.chat_template
    config.model_init_kwargs = config.model_init_kwargs or {}
    if args.model_revision:
        config.model_init_kwargs["revision"] = args.model_revision
    revision = config.model_init_kwargs.get("revision")
    if not revision:
        parser.error("Supply --model-revision or model_init_kwargs.revision")
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        parser.error("Use recipes/launch_sft.sh for distributed FSDP2 training")
    data = load_dataset(
        args.dataset or f"{owner}/smol-swarm-sft",
        args.dataset_config,
        revision=args.dataset_revision,
        split="train",
    )
    with config.main_process_first(desc="decode conversations"):
        data = decode_conversations(data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    apply_training_template(tokenizer, config)
    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=data,
        processing_class=tokenizer,
        callbacks=[CheckKernels()] if config.model_init_kwargs.get("use_kernels") else [],
    )
    plugin = trainer.accelerator.state.fsdp_plugin
    if not plugin or plugin.fsdp_version != 2 or not plugin.activation_checkpointing:
        raise RuntimeError("Expected FSDP2 with activation checkpointing")
    if trainer.is_world_process_zero():
        save_processor(
            args.model, revision, config.output_dir, trainer.processing_class.chat_template
        )
    trainer.accelerator.wait_for_everyone()
    trainer.train()
    if config.push_to_hub:
        trainer.push_to_hub()
    else:
        trainer.save_model()


if __name__ == "__main__":
    main()
