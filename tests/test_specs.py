"""Exercise upstream public launch models and the actual distributed launcher."""

from dataclasses import fields

import pytest
import yaml
from accelerate.commands.launch import _validate_launch_command, launch_command_parser
from accelerate.utils.launch import prepare_multi_gpu_env
from legion.harbor.spec import Spec, compile_spec
from legion.harbor.tools.bundle import build_tool_bundle
from legion.models import SwarmSpec, load_spec_yaml
from legion.sweep import SweepConfig
from transformers.models.qwen3_5 import modeling_qwen3_5
from trl import SFTConfig

from data.generate.run import plan
from scripts.sft import load_config
from smol_swarm import BENCHMARKS, RECIPE, ROOT

ENV = {"HF_NAMESPACE": "alice", "BOARD_SPACE": "board", "TRAIN_REVISION": "d" * 40}
GEN = ROOT / "data/generate"
EVAL = ROOT / "evaluation/specs"


@pytest.mark.parametrize(
    "path", sorted([*GEN.glob("*.yaml"), *EVAL.glob("*.yaml")]), ids=lambda p: p.name
)
def test_legion(path, tmp_path):
    if path.name == "sweep.yaml":
        config = SweepConfig.model_validate(load_spec_yaml(path.read_text()))
        [(cell, timeout)] = plan(["example"], "alice", "d" * 40)
        assert timeout == config.run_timeout == 10800
        spec = Spec.model_validate(cell)
        assert spec.task.selector == "example"
        assert config.spec == "team.yaml"
    else:
        spec = Spec.load(path, env=ENV)
    if path.parent == EVAL:
        bench = BENCHMARKS["benchmarks"][path.stem]
        assert spec.task.repo == bench["repo"]
        assert spec.task.revision == bench["revision"]
        assert spec.bucket_id == "alice/smol-swarm-evals"
    else:
        assert spec.task.repo == "alice/smol-swarm-tasks"
        assert spec.bucket_id == "alice/smol-swarm-traces"
    for key, value in BENCHMARKS["sampling"].items():
        assert getattr(spec.inference, key) == value
    bundle = build_tool_bundle(spec.tools_dir, spec.tools, tmp_path / "bundle")
    manifest = {
        "registry_commit": spec.task.revision,
        "dataset": spec.task.repo,
        "task": {
            "path": "tasks/" + spec.task.selector,
            "git_commit_id": spec.task.revision,
            "git_url": f"https://huggingface.co/datasets/{spec.task.repo}",
        },
    }
    actual = SwarmSpec.model_validate(compile_spec(spec, manifest, bundle).model_dump())
    assert actual.compute.kind == "hf-jobs"
    assert actual.inference.hf_jobs.flavor == "h200"
    assert actual.inference.api_key_env == "HF_INFERENCE_TOKEN"
    assert actual.types["agent"].harbor.config["environment"]["backend"] == "hf-sandbox"
    assert actual.types["agent"].replicas == 4


def test_accelerate_and_sft(monkeypatch, tmp_path):
    path = ROOT / "recipes/accelerate_configs/fsdp2.yaml"
    parser = launch_command_parser()
    args = parser.parse_args(["--config_file", str(path), "scripts/sft.py"])
    config = yaml.safe_load(path.read_text())
    assert set(config["fsdp_config"]) <= set(vars(args))
    resolved, _, *_ = _validate_launch_command(args)
    env = prepare_multi_gpu_env(resolved)
    assert resolved.num_processes == 8 and resolved.mixed_precision == "bf16"
    assert env["ACCELERATE_USE_FSDP"] == "true" and env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == env["FSDP_RESHARD_AFTER_FORWARD"] == "true"
    assert getattr(modeling_qwen3_5, env["FSDP_TRANSFORMER_CLS_TO_WRAP"])
    recipe = yaml.safe_load(RECIPE.read_text())
    assert set(recipe) <= {f.name for f in fields(SFTConfig)}
    assert recipe["bf16"] and recipe["push_to_hub"]
    assert recipe["model_init_kwargs"]["revision"] == BENCHMARKS["revision"]
    # Instantiate on CPU without Hub writes or a distributed process group.
    monkeypatch.chdir(tmp_path)
    recipe.update(use_cpu=True, push_to_hub=False)
    copy = tmp_path / "test.yaml"
    copy.write_text(yaml.safe_dump(recipe))
    train = load_config(copy, "alice")
    assert train.hub_model_id == "alice/SmolSwarm-9B-SFT"
    assert train.model_init_kwargs["attn_implementation"] == "sdpa"
    assert train.use_liger_kernel and train.assistant_only_loss and not train.packing
    assert not train.activation_checkpointing and not train.gradient_checkpointing
    assert train.num_train_epochs == 3 and train.seed == 42 and train.max_length == 131072
    assert train.learning_rate == 1e-5 and train.lr_scheduler_type == "cosine"
    assert train.get_warmup_steps(100) == 3 and train.report_to == ["trackio"]
    assert (
        train.per_device_train_batch_size
        * train.gradient_accumulation_steps
        * resolved.num_processes
        == 32
    )
