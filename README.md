# Neural ODE: experiments and source material (Team 4)

Repository for the CSC_51076_EP final project, *Optimisation and Responsible AI*
(Ecole polytechnique / IP Paris, instructor Hossein Matin). The graded object is the
group presentation on **9 December 2026**; everything here is traceable evidence
behind it.

Selected paper: Chen, Rubanova, Bettencourt and Duvenaud (2018), *Neural Ordinary
Differential Equations*, NeurIPS, arXiv:1806.07366v6. The mandatory course bridge is
*training through an ODE solver with the adjoint method, which is the costate /
Lagrange multiplier of the dynamics*.

## Quickstart

```bash
git clone --recurse-submodules https://github.com/KpihX/neural-ode.git
cd neural-ode
make sync         # uv sync (UV-FIRST, never pip)
make check        # dash gate, then notebook output/metrics contract
make execute-nbs  # nbconvert --execute --inplace, then verify
make status       # git status + short inventory

# Build the presentation submodule from scratch
cd neural-ode-presentation
make build        # uv sync, figs, anims, check, deck, preview
```

Python >= 3.12. JAX runs in **64-bit mode** in every notebook
(`jax.config.update("jax_enable_x64", True)`) to match the course labs.

## Repository map

| Path | Responsibility | Rule |
|---|---|---|
| `nbs/00_setup_and_solvers.ipynb` | ResNet as Euler, RK4/diffrax, convergence orders, Picard failure modes | executed, numbers in `figures_out/metrics.json` |
| `nbs/01_adjoint_bridge_and_ode_net.ipynb` | Pontryagin costate bridge, Algorithm 1, gradient checks, memory, 2D ODE-Net | executed, numbers in `figures_out/metrics.json` |
| `nbs/02_lab2_pendulum_neural_ode.ipynb` | Exact Lab 2 pendulum: 3-way benchmark (Discrete NN vs Chen et al. Neural ODE vs Dissipative pH-ODE) | executed, numbers in `figures_out/metrics.json` |
| `nbs/02_part2_continuous_normalizing_flows.ipynb` | Part II (Hamed Sare): Theorem 1 checks, planar CNF vs planar flow on two moons, width vs depth, costate of log p, solver cost, kinetic regularization | executed, numbers in `figures_out/metrics.json` (sections `notebook_03a` to `notebook_03d`) |
| `nbs/04_part3_latent_ode_todo.ipynb` | Starter for Hamza Guelzim (Latent ODEs) | TODO, intentionally not executed |
| `nbs/figures_out/` | Verified PNGs, `pendulum_trajectories.npz`, and `metrics.json` | tracked, one source of truth for slide numbers |
| `refs/` | Paper PDF, topic PDF, three shallow upstream clones | local source material, gitignored |
| `scripts/` | Meta-code only: dash gate, notebook verification, figure export | zero experiment logic |
| `neural-ode-presentation/` | Slide deck as a git submodule (`KpihX/neural-ode-presentation`) | 17 main slides + 5 annexes, 2 MP4s |

`metrics.json` is append-only by notebook: `00` creates it, `01` and `02` add their
own top-level sections. No number in the slides may be invented; every cited value
must appear there.

## Ownership (confirmed 28 November 2026)

| Part | Owner | Notebook |
|---|---|---|
| 1, ODE-NET | KpihX | `01`, `02` (plus `00` as the Lab 0 / HW1 bridge) |
| 2, CNF | Hamed Sare | `02_part2` (metrics sections `notebook_03a` to `notebook_03d`) |
| 3, Latent ODE | Hamza Guelzim | `04` |

Finish work by **2 December 2026**; reserve 2 to 9 December for presentation prep;
weekly 30-minute check-in. Team 4's preferred-time cell in the shared sheet is still
empty and must be filled.

## Provenance and AI disclosure

The former presentation workspace `final/` was copied byte-for-byte to
`/var/tmp/opti-ai-final-backup.bak` before this repository was created, and its PDFs
and course rules were carried over here. That backup also seeds the Stage 3
presentation submodule. Generative AI was used for scaffolding, writing polish and
code assistance in this repository, as disclosed here in compliance with the course
rule; all numerical results come from executed notebooks written and verified in
this repo. See `RULES.md` and `SOURCES.md`.
