"""Fine-tune the text policy on one GPU or under Accelerate FSDP2."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import Features, Json, List, Value, load_dataset
from kernels import Mode, get_kernelized_layers, get_loaded_kernels
from transformers import AutoProcessor, AutoTokenizer, TrainerCallback
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from trl import SFTConfig, SFTTrainer

from smol_swarm import ROOT, hub_id, model_id_or_path, namespace
from smol_swarm.templates import set_training_template

RECIPE = ROOT / "recipes/SmolSwarm-9B/sft/config.yaml"


def load_config(path, owner):
    values = yaml.safe_load(path.read_text())
    if "trackio" in (values.get("report_to") or []):
        values.setdefault("trackio_space_id", "smol-swarms-experiments")
    for field in ("hub_model_id", "trackio_space_id"):
        if values.get(field):
            values[field] = hub_id(values[field], owner)
    # model_name_or_path belongs to TRL's ModelConfig, not SFTConfig.
    model = values.pop("model_name_or_path", None)
    if model:
        model = model_id_or_path(model, owner)
    return model, SFTConfig(**values)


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
    set_training_template(
        tokenizer, assistant_only_loss=config.assistant_only_loss, log=config.process_index == 0
    )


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
    parser.add_argument("--dataset", default="smol-swarm-sft", help="Dataset name or owner/name")
    parser.add_argument("--dataset-config", help="Optional dataset configuration name")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--namespace", help="Hub account or organization for artifacts")
    parser.add_argument("--model", help="Override model_name_or_path in the recipe")
    parser.add_argument("--model-revision", help="Required when changing the base model")
    args = parser.parse_args()
    owner = args.namespace or namespace()
    model, config = load_config(args.config, owner)
    if args.model:
        args.model = model_id_or_path(args.model, owner)
        if args.model != model and not args.model_revision:
            parser.error("Supply --model-revision for a custom --model")
        model = args.model
    if not model:
        parser.error("Supply model_name_or_path in the recipe or use --model and --model-revision")
    if args.chat_template:
        config.chat_template_path = args.chat_template
    config.model_init_kwargs = config.model_init_kwargs or {}
    if args.model_revision:
        config.model_init_kwargs["revision"] = args.model_revision
    revision = config.model_init_kwargs.get("revision")
    if not revision:
        parser.error("Supply --model-revision or model_init_kwargs.revision")
    data = load_dataset(
        hub_id(args.dataset, owner),
        name=args.dataset_config,
        revision=args.dataset_revision,
        split="train",
    )
    with config.main_process_first(desc="decode conversations"):
        data = decode_conversations(data)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    apply_training_template(tokenizer, config)
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=data,
        processing_class=tokenizer,
        callbacks=[CheckKernels()] if config.model_init_kwargs.get("use_kernels") else [],
    )
    plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
    if trainer.accelerator.num_processes > 1 and (
        not plugin or plugin.fsdp_version != 2 or not plugin.activation_checkpointing
    ):
        raise RuntimeError("Expected FSDP2 with activation checkpointing")
    if trainer.is_world_process_zero():
        save_processor(model, revision, config.output_dir, trainer.processing_class.chat_template)
    trainer.accelerator.wait_for_everyone()
    trainer.train()
    if config.push_to_hub:
        trainer.push_to_hub()
    else:
        trainer.save_model()
    # Keep every FSDP rank alive until rank zero finishes writing or uploading.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
