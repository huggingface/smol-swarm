# AGRPO

This directory is reserved for the upcoming AGRPO recipe. Start with the
[supervised recipe](../sft/config_sft.yaml) to train the initial policy.

Use the same public Trackio Space as supervised training, with a separate
project for reinforcement learning.

```yaml
report_to: [trackio]
project: rl
trackio_space_id: ${HF_NAMESPACE}/smol-swarms-experiments
trackio_static_space_id: false
hub_private_repo: false
```
