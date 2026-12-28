#!/usr/bin/env python3
"""Meta-script: execute notebooks, validate outputs, and audit metrics.json.

This file contains NO mathematical or experimental logic. It only:
  1. runs `uv run jupyter nbconvert --to notebook --execute --inplace`,
  2. checks that executed code cells have outputs and no error outputs,
  3. checks that exported figures exist,
  4. checks that metrics.json is finite JSON and carries every headline number.
All science lives in nbs/*.ipynb.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NB_DIR = REPO / "nbs"
OUT_DIR = NB_DIR / "figures_out"
METRICS = OUT_DIR / "metrics.json"

EXECUTED = (
    "01_part1_ode_net_and_ph_ode.ipynb",
    "02_part2_continuous_normalizing_flows.ipynb",
)

EXPECTED_FIGURES = (
    "00_resnet_solvers.png",
    "00_convergence.png",
    "00_picard_failures.png",
    "01_gradient_check.png",
    "01_memory_scaling.png",
    "01_solver_tolerance.png",
    "01_backward_drift.png",
    "01_vector_field.png",
    "01_classification.png",
    "02_data_regions.png",
    "02_rollouts.png",
    "02_phase_portrait.png",
    "02_energy.png",
    "02_lab3_sensitivity.png",
    "03a_linear_flow.png",
    "03a_mass_conservation.png",
    "03a_jacobi.png",
    "03a_hutchinson.png",
    "03b_learning_curves.png",
    "03b_densities.png",
    "03b_transport.png",
    "03c_width_vs_depth.png",
    "03c_costate.png",
    "03c_solver_steps.png",
    "03c_tolerance.png",
    "03c_det_vs_trace.png",
    "03d_kinetic_sweep.png",
    "03d_paths_and_densities.png",
)

# Headline numbers cited in the slides. Each dotted path must exist in metrics.json.
REQUIRED_NUMBERS = {
    "notebook_00": (
        "jax_enable_x64",
        "resnet_equivalence.max_abs_diff",
        "convergence.double_integrator.euler_order",
        "convergence.double_integrator.rk4_order",
        "convergence.damped_pendulum.euler_order",
        "convergence.damped_pendulum.rk4_order",
        "solvers.tsit5_steps",
        "solvers.dopri5_steps",
        "well_posedness.blowup.analytical_blowup_time",
        "well_posedness.relay.final_amplitude",
    ),
    "notebook_01": (
        "gradient_checks.alg1_vs_ad_rk4_rel",
        "gradient_checks.alg1_vs_ad_diffrax_rel",
        "gradient_checks.alg1_vs_fd_rel",
        "memory.backprop_retained_bytes",
        "memory.adjoint_retained_bytes",
        "solvers.tolerances",
        "solvers.steps",
        "solvers.train_wallclock_s",
        "backward_drift.smooth",
        "backward_drift.stiff",
        "backward_drift.checkpoint_1",
        "backward_drift.checkpoint_8",
        "classification.resnet_params",
        "classification.odenet_params",
        "classification.odenet_test_acc",
        "classification.resnet_test_acc",
        "classification.nfe_values",
    ),
    "notebook_02": (
        "physics.g_over_l",
        "physics.c",
        "physics.dt",
        "models.discrete.params",
        "models.neural_ode.params",
        "models.ph_ode.params",
        "models.ph_ode.recovered_g_over_l",
        "models.ph_ode.recovered_c",
        "rollout_rmse.1x.discrete",
        "rollout_rmse.1x.continuous",
        "rollout_rmse.1x.ph_ode",
        "rollout_rmse.4x.discrete",
        "rollout_rmse.4x.continuous",
        "rollout_rmse.4x.ph_ode",
        "rollout_rmse.ood_1x.ph_ode",
        "energy_drift.discrete",
        "energy_drift.continuous",
        "energy_drift.ph_ode",
        "cost.discrete_wallclock_s",
        "cost.continuous_wallclock_s",
        "cost.ph_ode_wallclock_s",
    ),
    "notebook_03a": (
        "theorem1_linear.max_logp_error",
        "mass_conservation.integral",
        "jacobi_slope",
        "hutchinson",
    ),
    "notebook_03b": (
        "trace_closed_form_error",
        "nf_K64.test_nll",
        "nf_K64.mass",
        "cnf_M64.test_nll",
        "cnf_M64.params",
        "cnf_M64.params_planar",
        "cnf_M64.params_gate",
        "cnf_M64.mass",
    ),
    "notebook_03c": (
        "width_vs_depth",
        "costate.max_abs_a_ell_minus_1",
        "adjoint_vs_backprop_rel_error",
        "solver_steps.first",
        "solver_steps.last",
        "tolerance_sweep.points",
        "det_vs_trace.ratio_at_256",
    ),
    "notebook_03d": (
        "lambdas",
        "runs",
    ),
}


def _get(data: dict, dotted: str):
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant in metrics.json: {token}")


def execute(notebooks: list[str], timeout: int) -> int:
    for name in notebooks:
        nb = NB_DIR / name
        if not nb.is_file():
            print(f"MISSING notebook: {nb}")
            return 1
        cmd = [
            "uv",
            "run",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            f"--ExecutePreprocessor.timeout={timeout}",
            str(nb.relative_to(REPO)),
        ]
        print("EXEC:", " ".join(cmd), flush=True)
        result = subprocess.run(cmd, cwd=REPO, check=False)
        if result.returncode != 0:
            print(f"FAILED execution: {name} (exit {result.returncode})")
            return result.returncode
    return 0


def check(notebooks: list[str]) -> int:
    errors: list[str] = []

    for name in notebooks:
        nb = NB_DIR / name
        if not nb.is_file():
            errors.append(f"missing notebook: {name}")
            continue
        data = json.loads(nb.read_text(encoding="utf-8"))
        for i, cell in enumerate(data.get("cells", []), 1):
            source = "".join(cell.get("source", []))
            if "\u2013" in source or "\u2014" in source:
                errors.append(f"{name}: use ASCII dashes in cell {i}")
        code = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        unexecuted = [i for i, c in enumerate(code) if c.get("execution_count") is None]
        if unexecuted:
            errors.append(f"{name}: unexecuted code cells {unexecuted[:10]}")
        for i, c in enumerate(code):
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    errors.append(f"{name}: error output in code cell {i}: {out.get('ename')}")

    for name in EXPECTED_FIGURES:
        path = OUT_DIR / name
        if not path.is_file() or path.stat().st_size < 1000:
            errors.append(f"missing or empty figure: {path.name}")

    trajectories = OUT_DIR / "pendulum_trajectories.npz"
    if not trajectories.is_file() or trajectories.stat().st_size == 0:
        errors.append(f"missing or empty trajectory archive: {trajectories.name}")

    if not METRICS.is_file():
        errors.append(f"missing {METRICS.relative_to(REPO)}")
        report(errors)
        return 1

    try:
        metrics = json.loads(METRICS.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        errors.append(f"metrics.json is not finite JSON: {exc}")
        report(errors)
        return 1

    for section, paths in REQUIRED_NUMBERS.items():
        if section not in metrics:
            errors.append(f"metrics.json missing section: {section}")
            continue
        for dotted in paths:
            value = _get(metrics[section], dotted)
            if value is None:
                errors.append(f"metrics.json missing {section}.{dotted}")
            elif isinstance(value, float) and not math.isfinite(value):
                errors.append(f"metrics.json non-finite {section}.{dotted}")

    report(errors)
    return 1 if errors else 0


def report(errors: list[str]) -> None:
    if errors:
        print(f"verify_notebooks FAILED ({len(errors)} problem(s)):")
        for err in errors:
            print(f"  - {err}")
    else:
        print("verify_notebooks OK: notebooks executed, figures present, metrics complete and finite")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="execute notebooks in place")
    parser.add_argument("--check-only", action="store_true", help="validate outputs only")
    parser.add_argument("--notebooks", nargs="+", default=list(EXECUTED))
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if not (args.execute or args.check_only):
        parser.error("pass --execute or --check-only")
    if args.execute:
        rc = execute(args.notebooks, args.timeout)
        if rc != 0:
            return rc
    return check(args.notebooks if args.execute else list(EXECUTED))


if __name__ == "__main__":
    sys.exit(main())
