"""Exercise upstream public launch models and the actual distributed launcher."""

import subprocess
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import yaml
from accelerate.commands.launch import _validate_launch_command, launch_command_parser
from accelerate.utils.launch import prepare_multi_gpu_env
from legion.harbor.spec import Spec, compile_spec, substitute
from legion.harbor.tools.bundle import build_tool_bundle
from legion.models import SwarmSpec, load_spec_yaml
from legion.sweep import SweepConfig
from transformers.integrations import TrackioCallback
from transformers.models.qwen3_5 import modeling_qwen3_5
from trl import SFTConfig

from data.generate.run import plan
from scripts.sft import RECIPE, load_config
from smol_swarm import BENCHMARKS, ROOT
from smol_swarm.jobs import resolve_targets

ENV = {"BOARD_SPACE": "board"}
GEN = ROOT / "data/generate"
EVAL = ROOT / "evaluation/specs"


def load_team(path):
    cell = substitute(load_spec_yaml(path.read_text()), ENV)
    resolve_targets(cell, "alice")
    return Spec.load(path, data=cell)


@pytest.mark.parametrize(
    "path", sorted([*GEN.glob("*.yaml"), *EVAL.glob("*.yaml")]), ids=lambda p: p.name
)
def test_legion(path, tmp_path):
    if path.name == "sweep.yaml":
        config = SweepConfig.model_validate(load_spec_yaml(path.read_text()))
        [(cell, timeout)] = plan(["example"], "alice")
        assert timeout == config.run_timeout == 10800
        spec = Spec.model_validate(cell)
        assert spec.task.selector == "example"
        assert config.spec == "team.yaml"
    else:
        spec = load_team(path)
    assert spec.task.revision == "main"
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
    # HF Jobs rebuilds this bundle from the Legion worker environment.
    assert bundle.sha256 == "cb61f3d7b143485058cd4de0e64970683142a8e3ea62751ba1b4974a210f1193"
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
    assert actual.inference.revision == BENCHMARKS["revision"] == "main"
    assert actual.inference.hf_jobs.flavor == "h200"
    assert actual.inference.api_key_env == "HF_INFERENCE_TOKEN"
    assert actual.types["agent"].harbor.config["environment"]["backend"] == "hf-sandbox"
    assert actual.types["agent"].replicas == 4


def test_endpoint_model_names():
    cell = load_spec_yaml((GEN / "team.yaml").read_text())
    cell["model"] = "gpt-4o"
    cell["inference"] = {"urls": ["https://api.openai.com/v1"]}
    roles = {
        "hosted": {"model": "served-name"},
        "router": {"model": "chat", "inference": {"hf_router": {}}},
        "worker": {"model": "agent", "inference": {"hf_jobs": {"flavor": "h200"}}},
    }
    cell["agents"] = {"roles": roles}
    resolve_targets(cell, "alice")
    assert cell["model"] == "gpt-4o"
    assert roles["hosted"]["model"] == "served-name"
    assert roles["router"]["model"] == "alice/chat"
    assert roles["worker"]["model"] == "alice/agent"

    cell["inference"] = {"hf_jobs": {"flavor": "h200"}}
    roles["hosted"] = {"inference": {"urls": ["https://api.openai.com/v1"]}}
    resolve_targets(cell, "alice")
    assert cell["model"] == "alice/gpt-4o"
    assert roles["hosted"]["model"] == "gpt-4o"


def test_invalid_trace_bucket():
    cell = load_spec_yaml((GEN / "team.yaml").read_text())
    cell["bucket_id"] = "hf://buckets/name"
    with pytest.raises(ValueError, match="owner/name"):
        resolve_targets(cell, "alice")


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
    assert recipe["model_name_or_path"] == BENCHMARKS["model"]
    assert set(recipe) - {"model_name_or_path"} <= {f.name for f in fields(SFTConfig)}
    assert recipe["bf16"] and recipe["push_to_hub"]
    assert recipe["model_init_kwargs"]["revision"] == BENCHMARKS["revision"]
    # Instantiate on CPU without Hub writes or a distributed process group.
    monkeypatch.chdir(tmp_path)
    recipe.update(use_cpu=True, push_to_hub=False)
    copy = tmp_path / "test.yaml"
    copy.write_text(yaml.safe_dump(recipe))
    model, train = load_config(copy, "alice")
    assert model == recipe["model_name_or_path"]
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
    assert train.model_init_kwargs["attn_implementation"] == "kernels-community/flash-attn4"
    assert train.model_init_kwargs["use_kernels"] is True
    assert "use_cache" not in train.model_init_kwargs
    assert train.save_strategy == "no" and train.hub_strategy == "end"
    assert not train.use_liger_kernel and train.loss_type == "nll"
    assert train.assistant_only_loss and not train.packing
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


@pytest.mark.parametrize(
    "options,owner",
    [([], "your-username"), (["--namespace", "org"], "org"), (["--namespace=org"], "org")],
)
def test_launcher_namespace(monkeypatch, options, owner):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    output = subprocess.check_output(
        [ROOT / "recipes/launch_sft.sh", "--dry-run", *options, "--dataset", "other-org/train"],
        text=True,
    )
    assert f"--namespace {owner} --label project=sft" in output
    assert (
        f"train recipes/accelerate_configs/fsdp2.yaml --namespace {owner} --dataset other-org/train"
        in output
    )
    assert "TRACKIO_SPACE_ID=" not in output


@pytest.mark.parametrize("rank", [0, 1])
def test_training_template_resolution(monkeypatch, capsys, rank):
    from scripts import sft

    resolve = Mock(side_effect=["training", None])
    monkeypatch.setattr("smol_swarm.templates.get_training_chat_template", resolve)
    tokenizer = SimpleNamespace(chat_template="original")
    config = SimpleNamespace(chat_template_path=None, process_index=rank, assistant_only_loss=True)
    sft.apply_training_template(tokenizer, config)
    resolve.assert_called_once_with(tokenizer, require_prefix_preservation=True)
    assert tokenizer.chat_template == "training"
    assert ("prefix-preserving" in capsys.readouterr().out) == (rank == 0)
    sft.apply_training_template(tokenizer, config)
    assert tokenizer.chat_template == "training"
    config.chat_template_path = "custom.jinja"
    sft.apply_training_template(tokenizer, config)
    assert resolve.call_count == 2


@pytest.mark.parametrize("explicit", [False, True])
def test_model_publication(tmp_path, explicit, caplog):
    import torch
    from datasets import Dataset
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (
        AutoProcessor,
        GPT2Config,
        GPT2LMHeadModel,
        Qwen2VLImageProcessor,
        Qwen3_5Tokenizer,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )
    from trl import SFTTrainer
    from trl.chat_template_utils import (
        has_generation_markers,
        is_chat_template_prefix_preserving,
        is_chat_template_stop_token_trained,
        qwen3_5_nothink_training_chat_template,
        qwen3_5_think_chat_template,
        qwen3_5_think_training_chat_template,
    )

    from scripts.sft import apply_training_template, save_processor

    model = tmp_path / "model"
    output = tmp_path / "checkpoint"
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        video_processor=Qwen3VLVideoProcessor(),
        tokenizer=Qwen3_5Tokenizer(
            vocab={token: i for i, token in enumerate(ByteLevel.alphabet())},
            eos_token="<|im_end|>",
            chat_template=qwen3_5_think_chat_template,
        ),
        chat_template=qwen3_5_think_chat_template,
    )
    processor.save_pretrained(model)
    tokenizer = processor.tokenizer
    expected = qwen3_5_think_training_chat_template
    path = tmp_path / "custom.jinja"
    if explicit:
        expected = qwen3_5_nothink_training_chat_template
        path.write_text(expected)
    config = SFTConfig(
        output_dir=str(output),
        use_cpu=True,
        report_to="none",
        bf16=False,
        assistant_only_loss=True,
        chat_template_path=str(path) if explicit else None,
    )
    apply_training_template(tokenizer, config)
    messages = [
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": "Hello!"},
    ]
    data = Dataset.from_dict({"messages": [messages]})
    trainer = SFTTrainer(
        model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_embd=8, n_head=1, n_layer=1)),
        args=config,
        processing_class=tokenizer,
        train_dataset=data,
    )
    active = trainer.processing_class
    assert active.chat_template == expected
    assert trainer.chat_template is None  # No transient preprocessing override needed.
    assert has_generation_markers(expected)
    assert is_chat_template_prefix_preserving(active)
    assert is_chat_template_stop_token_trained(active)
    assert "does not include the assistant turn" not in caplog.text
    batch = trainer.data_collator([trainer.train_dataset[0]])
    supervised = batch["labels"][0]
    text = active.decode(supervised[supervised != -100])
    assert "Hello!" in text and "Say hello." not in text
    with torch.no_grad():
        assert torch.isfinite(trainer.compute_loss(trainer.model, batch))

    save_processor(model, "main", output, active.chat_template)
    saved = AutoProcessor.from_pretrained(output)
    assert saved.chat_template == saved.tokenizer.chat_template == expected
    trainer.save_model()
    saved = AutoProcessor.from_pretrained(output)
    assert saved.chat_template == saved.tokenizer.chat_template == expected
    assert isinstance(saved, Qwen3VLProcessor)
    assert isinstance(saved.image_processor, Qwen2VLImageProcessor)
    assert isinstance(saved.video_processor, Qwen3VLVideoProcessor)


def test_training_kernels(monkeypatch, capsys):
    import torch
    from transformers import Qwen3_5TextConfig

    from scripts.sft import CheckKernels

    info = SimpleNamespace(repo_id="kernels-community/fla", revision="main")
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
@pytest.mark.parametrize("main_rank,cuda", [(True, True), (False, True), (True, False)])
def test_custom_revision_and_single_save(monkeypatch, publish, main_rank, cuda, tmp_path):
    import sys
    from contextlib import nullcontext

    from scripts import sft

    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    monkeypatch.setattr(sft, "load_config", Mock(return_value=("alice/base", None)))
    monkeypatch.setattr(sys, "argv", ["sft.py", "--model", "alice/custom"])
    with pytest.raises(SystemExit):
        sft.main()
    path = tmp_path / "custom.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *sys.argv,
            "--model-revision",
            "custom-branch",
            "--config",
            str(path),
            "--chat-template",
            "staged.jinja",
        ],
    )
    config = SimpleNamespace(
        model_init_kwargs={"revision": "old"},
        output_dir="output",
        push_to_hub=publish,
        chat_template_path="custom.jinja",
        main_process_first=Mock(return_value=nullcontext()),
    )
    monkeypatch.setattr(sft, "load_config", Mock(return_value=("alice/base", config)))
    monkeypatch.setattr(sft, "load_dataset", Mock())
    tokenizer = Mock()
    monkeypatch.setattr(sft, "AutoTokenizer", tokenizer)
    events = Mock()
    monkeypatch.setattr(sft, "save_processor", events.save_processor)
    monkeypatch.setattr(sft, "torch", events.torch)
    events.torch.cuda.is_available.return_value = cuda
    trainer = events.trainer
    trainer.is_world_process_zero.return_value = main_rank
    trainer.processing_class.chat_template = "custom"
    trainer.accelerator.num_processes = 8
    trainer.accelerator.state.fsdp_plugin.fsdp_version = 2
    monkeypatch.setattr(sft, "SFTTrainer", Mock(return_value=trainer))
    sft.main()
    sft.load_config.assert_called_once_with(path, "alice")
    assert sft.SFTTrainer.call_args.kwargs["model"] == "alice/custom"
    assert not sft.SFTTrainer.call_args.kwargs["callbacks"]
    assert config.model_init_kwargs["revision"] == "custom-branch"
    assert config.chat_template_path == "staged.jinja"
    tokenizer.from_pretrained.assert_called_once_with("alice/custom", revision="custom-branch")
    expected = [call.trainer.is_world_process_zero()]
    if main_rank:
        expected.append(call.save_processor("alice/custom", "custom-branch", "output", "custom"))
    expected.extend(
        [
            call.trainer.accelerator.wait_for_everyone(),
            call.trainer.train(),
            call.trainer.push_to_hub() if publish else call.trainer.save_model(),
            call.torch.cuda.is_available(),
        ]
    )
    if cuda:
        expected.append(call.torch.cuda.synchronize())
    expected.append(call.trainer.accelerator.wait_for_everyone())
    assert events.mock_calls == expected


def test_local_model_and_default_trackio(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ckpt").mkdir()
    path = tmp_path / "local.yaml"
    path.write_text("model_name_or_path: ckpt\nreport_to: trackio\nuse_cpu: true\n")
    model, config = load_config(path, "org")
    assert model == "ckpt"
    assert config.trackio_space_id == "org/smol-swarms-experiments"


@pytest.mark.parametrize(
    "options,expected,config_name",
    [
        ([], "org/smol-swarm-sft", None),
        (["--dataset", "builds"], "org/builds", None),
        (["--dataset", "bob/builds"], "bob/builds", None),
        (["--dataset", "builds", "--dataset-config", "verified"], "org/builds", "verified"),
    ],
)
@pytest.mark.parametrize("explicit", [True, False])
def test_single_gpu_uses_recipe_model(
    monkeypatch, tmp_path, options, expected, config_name, explicit
):
    import sys

    from scripts import sft

    values = yaml.safe_load(RECIPE.read_text())
    values.update(model_name_or_path="model", use_cpu=True, push_to_hub=False)
    if explicit:
        values.update(hub_model_id="bob/sft", trackio_space_id="metrics/community")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    monkeypatch.setattr(
        sys, "argv", ["sft.py", "--config", str(path), "--namespace", "org", *options]
    )
    monkeypatch.setattr(sft, "load_dataset", Mock())
    monkeypatch.setattr(sft, "AutoTokenizer", Mock())
    monkeypatch.setattr(sft, "apply_training_template", Mock())
    monkeypatch.setattr(sft, "save_processor", Mock())
    trainer = Mock()
    trainer.accelerator.num_processes = 1
    trainer.accelerator.state = SimpleNamespace()
    monkeypatch.setattr(sft, "SFTTrainer", Mock(return_value=trainer))
    sft.main()
    sft.load_dataset.assert_called_once_with(
        expected, name=config_name, revision="main", split="train"
    )
    config = sft.SFTTrainer.call_args.kwargs["args"]
    assert config.hub_model_id == ("bob/sft" if explicit else "org/SmolSwarm-9B-SFT")
    assert config.trackio_space_id == (
        "metrics/community" if explicit else "org/smol-swarms-experiments"
    )
    sft.AutoTokenizer.from_pretrained.assert_called_once_with("org/model", revision="main")
    assert sft.SFTTrainer.call_args.kwargs["model"] == "org/model"
    assert sft.save_processor.call_args.args[0] == "org/model"
    trainer.train.assert_called_once()
    trainer.accelerator.num_processes = 2
    with pytest.raises(RuntimeError, match="Expected FSDP2"):
        sft.main()


def test_custom_launcher_paths(tmp_path):
    config = tmp_path / "custom recipe.yaml"
    config.write_text("output_dir: custom\n")
    template = tmp_path / "my template.jinja"
    template.write_text("{{ messages }}")
    output = subprocess.check_output(
        [
            ROOT / "recipes/launch_sft.sh",
            "--chat-template",
            template,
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
    assert "--chat-template selected-chat-template.jinja" in output
    assert "--config selected-sft.yaml" in output and "--model alice/custom" in output
    assert "--model-revision new" in output


@pytest.mark.parametrize("assistant_only", [True, False])
def test_unknown_tool_template_fallback(assistant_only, caplog):
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen3_5Tokenizer
    from trl.chat_template_utils import is_chat_template_prefix_preserving, supports_tool_calling

    from scripts.sft import apply_training_template

    # A turn count in the prompt changes the prefix as soon as a tool replies.
    custom = """{{ messages|length }}
    {% for m in messages %}
    {% if m.role == 'assistant' %}
    {% generation %}{{ m.content }}{{ m.tool_calls|default([])|tojson }}{% endgeneration %}
    {% else %}{{ m.content }}{% endif %}
    {% endfor %}"""
    tokenizer = Qwen3_5Tokenizer(
        vocab={token: i for i, token in enumerate(ByteLevel.alphabet())}, chat_template=custom
    )
    assert supports_tool_calling(tokenizer)
    assert not is_chat_template_prefix_preserving(tokenizer)
    config = SimpleNamespace(
        chat_template_path=None, process_index=0, assistant_only_loss=assistant_only
    )
    apply_training_template(tokenizer, config)
    assert "chat_template_path" in caplog.text
    assert tokenizer.chat_template == custom
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": "prompt"}, {"role": "assistant", "content": "response"}],
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    assert any(encoded["assistant_masks"])
    if assistant_only:
        tokenizer.chat_template = custom.replace("{% generation %}", "").replace(
            "{% endgeneration %}", ""
        )
        with pytest.raises(ValueError, match="generation markers"):
            apply_training_template(tokenizer, config)
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="chat_template_path"):
        apply_training_template(tokenizer, config)


def test_json_conversation_columns():
    import json

    from datasets import Dataset

    from scripts.sft import decode_conversations

    example = {
        "messages": [{"role": "user", "content": "test"}, {"role": "assistant", "content": "ok"}],
        "tools": [{"type": "function", "function": {"name": "read"}}],
    }
    raw = Dataset.from_list([{k: json.dumps(v) for k, v in example.items()}])
    data = decode_conversations(raw)
    assert data[0] == example
    assert decode_conversations(data) is data


def test_example_train_and_eval_prompts_match():
    [(cell, _)] = plan(["example"], "alice")
    train_spec = Spec.model_validate(cell)
    train = train_spec.loop
    expected_team_md = (GEN / "team.md").resolve()
    assert train_spec.team_file is not None
    assert (GEN / train_spec.team_file).resolve() == expected_team_md
    for name in ("aops-math", "smallmath"):
        eval_spec = load_team(EVAL / f"{name}.yaml")
        evaluation = eval_spec.loop
        assert train.prompt == evaluation.prompt
        assert train.final.prompt == evaluation.final.prompt
        assert eval_spec.team_file is not None
        assert (EVAL / eval_spec.team_file).read_text() == expected_team_md.read_text()
    generic = load_team(GEN / "team.yaml").loop
    assert "answer.txt" not in generic.prompt + generic.final.prompt
