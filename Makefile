SHELL := /bin/bash

NBS := nbs/00_setup_and_solvers.ipynb \
       nbs/01_adjoint_bridge_and_ode_net.ipynb \
       nbs/02_lab2_pendulum_neural_ode.ipynb

.PHONY: help sync check execute-nbs export-figs clean status

help:
	@echo "Targets: sync | check | execute-nbs | export-figs | clean | status"

## sync: create/sync the UV-managed environment (NEVER pip)
sync:
	uv sync

## check: prose dash gate first, then notebook output contract
## Explicit file list: central script scans git-tracked prose, but refs/ clones are
## gitignored and would be swept up by its local fallback before the first commit.
check:
	sh scripts/check-dashes.sh README.md RULES.md SOURCES.md AGENTS.md
	uv run python scripts/verify_notebooks.py --check-only

## execute-nbs: execute notebooks in place, then verify outputs and metrics
execute-nbs:
	uv run python scripts/verify_notebooks.py --execute

## export-figs: copy verified figures into the (Stage 3) presentation submodule
export-figs:
	uv run python scripts/export_figures.py

## clean: remove local caches and stale notebook outputs (never touch sources)
clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -not -path './refs/*' -prune -exec rm -rf {} +
	find . -type d -name .ipynb_checkpoints -not -path './refs/*' -prune -exec rm -rf {} +

## status: repository state and a short inventory
status:
	git status --short --branch
	@echo "--- notebooks ---"
	@ls -1 nbs/*.ipynb
	@echo "--- figures_out ---"
	@ls -1 nbs/figures_out/ | head -40
