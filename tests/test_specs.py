"""Exercise upstream public launch models and the actual distributed launcher."""

import subprocess
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from accelerate.commands.launch import _validate_launch_command, launch_command_parser
from accelerate.utils.launch import prepare_multi_gpu_env
from legion.harbor.spec import Spec, compile_spec
from legion.harbor.tools.bundle import build_tool_bundle
from legion.models import SwarmSpec, load_spec_yaml
from legion.sweep import SweepConfig
from transformers.integrations import TrackioCallback
from transformers.models.qwen3_5 import modeling_qwen3_5
from trl import SFTConfig

from data.generate.run import plan
from scripts.sft import RECIPE, load_config
from smol_swarm import BENCHMARKS, ROOT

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
    assert train.hub_private_repo is False
    assert train.project == "sft"
    assert train.trackio_space_id == "alice/smol-swarms-experiments"
    assert train.trackio_static_space_id is False
    # Exercise Transformers' real integration without contacting the Hub.
    callback = TrackioCallback()
    tracker = Mock()
    monkeypatch.setattr(callback, "_trackio", tracker)
    callback.setup(train, SimpleNamespace(is_world_process_zero=True), model=None)
    kwargs = tracker.init.call_args.kwargs
    assert kwargs["space_id"] == train.trackio_space_id
    assert kwargs["project"] == "sft" and kwargs["private"] is False
    assert train.model_init_kwargs["attn_implementation"] == "sdpa"
    assert train.model_init_kwargs["use_kernels"] is True
    assert "use_cache" not in train.model_init_kwargs
    assert train.save_strategy == "no" and train.hub_strategy == "end"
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


def test_launcher_trackio(monkeypatch):
    monkeypatch.setenv("HF_NAMESPACE", "alice")
    output = subprocess.check_output([ROOT / "recipes/launch_sft.sh", "--dry-run"], text=True)
    assert "--namespace alice" in output
    assert "--env TRACKIO_SPACE_ID=alice/smol-swarms-experiments" in output
    assert "--label project=sft" in output


def test_model_publication(tmp_path):
    from transformers import (
        AutoProcessor,
        Qwen2VLImageProcessor,
        Qwen3_5Tokenizer,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    from scripts.sft import save_processor

    model = tmp_path / "model"
    output = tmp_path / "checkpoint"
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        video_processor=Qwen3VLVideoProcessor(),
        tokenizer=Qwen3_5Tokenizer(),
    )
    processor.save_pretrained(model)
    save_processor(model, "main", output)
    processor.tokenizer.save_pretrained(output)
    saved = AutoProcessor.from_pretrained(output)
    assert isinstance(saved, Qwen3VLProcessor)
    assert isinstance(saved.image_processor, Qwen2VLImageProcessor)
    assert isinstance(saved.video_processor, Qwen3VLVideoProcessor)


def test_training_kernels(monkeypatch, capsys):
    import torch
    from transformers import Qwen3_5TextConfig

    from scripts.sft import CheckKernels

    info = SimpleNamespace(repo_id="kernels-community/fla", revision="d" * 40)
    monkeypatch.setattr("scripts.sft.get_loaded_kernels", lambda: [SimpleNamespace(repo_info=info)])
    callback = CheckKernels()
    state = SimpleNamespace(is_world_process_zero=True)
    model = Mock()
    args = SimpleNamespace(device=torch.device("cpu"))
    callback.on_train_begin(args, state, None, model)
    model.set_use_kernels.assert_not_called()
    args.device = torch.device("cuda")
    with torch.device("meta"):
        layer = modeling_qwen3_5.Qwen3_5GatedDeltaNet(Qwen3_5TextConfig(), 0)
    model.named_modules.return_value = [("delta", layer)]
    model.config.get_text_config.return_value.model_type = "llama"
    callback.on_train_begin(args, state, None, model)
    model.set_use_kernels.assert_not_called()
    model.config.get_text_config.return_value.model_type = Qwen3_5TextConfig.model_type
    model.config.get_text_config.return_value.layer_types = ["linear_attention"]
    with pytest.raises(RuntimeError, match="Missing training kernels"):
        callback.on_train_begin(args, state, None, model)
    for key in ("chunk_gated_delta_rule", "causal_conv1d_fn"):
        layer._kernel_funcs[key]._kernel_repo = object()
    callback.on_train_begin(args, state, None, model)
    assert f"{info.repo_id}@{info.revision}" in capsys.readouterr().out


@pytest.mark.parametrize("publish", [True, False])
def test_custom_revision_and_single_save(monkeypatch, publish, tmp_path):
    import sys

    from scripts import sft

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("HF_NAMESPACE", "alice")
    monkeypatch.setattr(sys, "argv", ["sft.py", "--model", "alice/custom"])
    with pytest.raises(SystemExit):
        sft.main()
    path = tmp_path / "custom.yaml"
    monkeypatch.setattr(
        sys, "argv", [*sys.argv, "--model-revision", "my-pin", "--config", str(path)]
    )
    config = SimpleNamespace(
        model_init_kwargs={"revision": "old"}, output_dir="output", push_to_hub=publish
    )
    monkeypatch.setattr(sft, "load_config", Mock(return_value=config))
    monkeypatch.setattr(sft, "load_dataset", Mock())
    tokenizer = Mock()
    monkeypatch.setattr(sft, "AutoTokenizer", tokenizer)
    save = Mock()
    monkeypatch.setattr(sft, "save_processor", save)
    trainer = Mock()
    trainer.accelerator.state.fsdp_plugin.fsdp_version = 2
    trainer.train.side_effect = lambda: save.assert_called_once_with(
        "alice/custom", "my-pin", "output"
    )
    monkeypatch.setattr(sft, "SFTTrainer", Mock(return_value=trainer))
    sft.main()
    sft.load_config.assert_called_once_with(path, "alice")
    assert not sft.SFTTrainer.call_args.kwargs["callbacks"]
    assert config.model_init_kwargs["revision"] == "my-pin"
    tokenizer.from_pretrained.assert_called_once_with("alice/custom", revision="my-pin")
    save.assert_called_once_with("alice/custom", "my-pin", "output")
    trainer.train.assert_called_once_with()
    assert trainer.save_model.call_count == int(not publish)
    assert trainer.push_to_hub.call_count == int(publish)


def test_custom_launcher_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_NAMESPACE", "alice")
    config = tmp_path / "custom recipe.yaml"
    config.write_text("output_dir: custom\n")
    output = subprocess.check_output(
        [
            ROOT / "recipes/launch_sft.sh",
            "--config",
            config,
            "--accelerate-config",
            ROOT / "recipes/accelerate_configs/fsdp2.yaml",
            "--model",
            "alice/custom",
            "--model-revision",
            "new",
            "--dry-run",
        ],
        cwd=tmp_path,
        text=True,
    )
    assert "train selected-accelerate.yaml" in output
    assert "--config selected-sft.yaml" in output and "--model alice/custom" in output
    assert "--model-revision new" in output
