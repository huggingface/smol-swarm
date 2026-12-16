# RL for SmolSwarm-9B

This recipe trains SmolSwarm-9B with reinforcement learning as a team of agents. Each rollout is a team of 4 agents working on the same math problem. Each agent has its own sandbox with `bash`, `read_file` and `write_file`, and the team shares a [Legion](https://github.com/huggingface/legion) message board. Each agent writes its answer to `/app/answer.txt`. The team's reward is the mean of its 4 agents' grades, and every agent's whole session becomes a training sample.

Training uses TRL's [`async_grpo_swarm`](https://github.com/huggingface/trl/tree/swarm-rl-example/examples/async_grpo_swarm) example (AsyncGRPO). The advantage is standardized across the teams on a problem and shared by all 4 agents of a team, as in the s³ recipe ([Jha et al., 2026](https://arxiv.org/abs/2611.08615)).

Everything runs on one [HF Job](https://huggingface.co/docs/huggingface_hub/guides/jobs), with every agent in its own HF Sandbox:

| Where | What runs |
| --- | --- |
| GPUs 4-7 | vLLM serves the policy (4 data-parallel engines) and receives new weights after each step |
| GPUs 0-3 | TRL trains the policy with FSDP2 |
| HF Sandboxes | one per agent: runs the agent's tools on its copy of the problem |
| Job port 8790 | `board_router.py`: the agents reach their team's board through it |

## Files

| File | What it is |
| --- | --- |
| [`../../launch_rl.sh`](../../launch_rl.sh) | Starts the HF Job from your machine |
| [`rl_job.sh`](rl_job.sh) | Runs inside the job: installs dependencies, starts vLLM and the board router, then the trainer |
| [`smoke.yaml`](smoke.yaml) | The smoke run's settings: tasks, team, rollouts and training |
| [`requirements.txt`](requirements.txt) | Pinned dependencies for the job |

## Before you start

- Sign in with `hf auth login`. Your account or organization needs access to HF Jobs and HF Sandboxes.
- The smoke config uses the private [HuggingFaceSwarms/aops-math-rl-tasks](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-rl-tasks) dataset and the `huggingfaceswarms/math-pi-python312` sandbox image. To use your own tasks, see [Configuration](#configuration).
- The job is billed. The smoke run uses one h200x8 for up to 2 hours, plus 64 sandboxes (16 teams of 4 agents).

## Run the smoke test

From the repository root, print the job command without submitting anything:

```bash
recipes/launch_rl.sh --dry-run
```

Then submit it:

```bash
recipes/launch_rl.sh
```

The smoke run trains 3 steps on 16 teams and saves nothing. `launch_rl.sh` prints the job ID. Follow the job with:

```bash
hf jobs logs <job-id>
```

A healthy run prints `vLLM up`, then the trainer's step logs. Each step takes several minutes, because a step waits for whole team episodes.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--config YAML` | `smoke.yaml` | The run's settings |
| `--namespace OWNER` | your account | The user or organization that runs the job |
| `--trl-dir DIR` | none | Use a local TRL checkout (its committed files at `TRL_REVISION`, default `HEAD`) instead of cloning TRL from GitHub |
| `--dry-run` | off | Print the job command only |
| other arguments | | Passed to the trainer, for example `--max_steps 10` |

Environment variables: `FLAVOR` (default `h200x8`), `TIMEOUT` (default `2h`), `TRL_REVISION` (TRL branch or commit; default `swarm-rl-example` until the example is merged into TRL) and `GIT_REVISION` (the commit of this repository to stage; default `HEAD`).

## Configuration

`smoke.yaml` is a TRL config. The settings you are most likely to change:

| Setting | In smoke.yaml | What it controls |
| --- | --- | --- |
| `model_name_or_path` | `Qwen/Qwen3.5-9B` | The policy. Set it to your SFT checkpoint to start from SmolSwarm-9B-SFT |
| `dataset_name`, `dataset_revision` | AoPS math tasks | A Hub dataset of [Harbor](https://github.com/laude-institute/harbor) tasks. `tasks_dir` takes a local directory instead |
| `num_tasks` | 64 | How many problems to sample from the dataset |
| `task_image` | smol-swarm's math image | The sandbox image. It needs a writable `/app` and `/tests` |
| `team_overrides` | | The team's settings: rounds, turns, tokens per turn, context, time limits and the board prompt |
| `num_generations` | 4 | Teams per problem. Advantages are computed within these teams |
| `max_concurrent_rollouts` | 16 | Teams running at once |
| `gradient_accumulation_steps` | 2 | Batches per optimizer step |
| `max_steps` | 3 | Training steps |

To log to Trackio, use a separate project on the same Space as the SFT recipe:

```yaml
report_to: [trackio]
project: rl
trackio_space_id: smol-swarms-experiments
trackio_static_space_id: false
```

To keep the trained model, set `save_strategy`, `output_dir` and `push_to_hub: true` with a `hub_model_id`.

## Scaling up

The smoke run fits on one node. TRL's example also has a [2-node config](https://github.com/huggingface/trl/blob/swarm-rl-example/examples/async_grpo_swarm/config.yaml), with 6 trainer GPUs and 10 vLLM engines, 128 teams at once and local Docker sandboxes. Its README covers throughput. One rollout process handles about 17 model calls a second, so raise `rollout_processes` as you add teams.
