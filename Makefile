.PHONY: style quality test dry-run
style:
	uv run ruff check --fix .
	uv run ruff format .
quality:
	uv run ruff check .
	uv run ruff format --check .
	bash -n recipes/launch_sft.sh recipes/launch_rl.sh recipes/SmolSwarm-9B/rl/rl_job.sh
test:
	uv run pytest
dry-run:
	uv run python data/generate/run.py --dry-run
	recipes/launch_sft.sh --dry-run
	recipes/launch_rl.sh --dry-run
	uv run python scripts/run_eval_suite.py --dry-run
