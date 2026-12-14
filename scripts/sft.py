"""Fine-tune the text policy under Accelerate FSDP2 and push a private Hub model."""

import argparse
import os
from pathlib import Path

import yaml
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from smol_swarm import BENCHMARKS, RECIPE, namespace


def load_config(path, owner):
    values = yaml.safe_load(path.read_text())
    values["hub_model_id"] = values["hub_model_id"].replace("${HF_NAMESPACE}", owner)
    return SFTConfig(**values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RECIPE)
    parser.add_argument("--dataset", help="Default to the caller's smol-swarm-sft dataset")
    parser.add_argument("--dataset-config", default="clean_relaxed_collab")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--model", default=BENCHMARKS["model"])
    args = parser.parse_args()
    owner = namespace()
    config = load_config(args.config, owner)
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("Use recipes/launch_sft.sh for the eight-process recipe")
    data = load_dataset(
        args.dataset or f"{owner}/smol-swarm-sft",
        args.dataset_config,
        revision=args.dataset_revision,
        split="train",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=config.model_init_kwargs["revision"]
    )
    trainer = SFTTrainer(
        model=args.model, args=config, train_dataset=data, processing_class=tokenizer
    )
    plugin = trainer.accelerator.state.fsdp_plugin
    if not plugin or plugin.fsdp_version != 2 or not plugin.activation_checkpointing:
        raise RuntimeError("Expected FSDP2 with activation checkpointing")
    trainer.train()
    trainer.save_model()
    if config.push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
