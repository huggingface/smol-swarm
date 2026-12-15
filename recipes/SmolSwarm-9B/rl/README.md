# AGRPO

This directory is reserved for the upcoming AGRPO recipe. Start with the
[supervised recipe](../sft/config.yaml) to train the initial policy.

Use the same public Trackio Space as supervised training, with a separate
project for reinforcement learning. The bare Space name uses your personal
account after login. For an organization, pass `--namespace my-org` to the
SFT launcher or set `trackio_space_id: my-org/smol-swarms-experiments`
to direct only metrics there. An explicit Space ID takes precedence.

```yaml
report_to: [trackio]
project: rl
trackio_space_id: smol-swarms-experiments
trackio_static_space_id: false
hub_private_repo: false
```
