# Sources and Provenance

Every numerical claim in the presentation must trace to one of the sources below
or to `nbs/figures_out/metrics.json`. Nothing is invented.

## Primary paper

- Chen, R. T. Q., Rubanova, Y., Bettencourt, J. and Duvenaud, D. (2018). *Neural
  Ordinary Differential Equations.* Advances in Neural Information Processing
  Systems (NeurIPS 2018), Montreal, Canada.
  - Local copy: `refs/chen2018_neural_ode.pdf`, arXiv:1806.07366v6, dated 9 Oct 2026.
  - The v6 text includes the Figure 3c correction: the backward/forward NFE ratio
    median is about 0.8, not 0.5 (an earlier logging bug reported by Vanni et al.,
    2026). This is verified numerically in `nbs/01_adjoint_bridge_and_ode_net.ipynb`.
- Course topic list: `refs/Final_topics.pdf` (15 candidate projects, paper #1 with
  the mandatory adjoint/costate bridge).

## Official code clones in `refs/` (source material, not authored here)

| Clone | Upstream | License | Use in this project |
|---|---|---|---|
| `refs/torchdiffeq` | https://github.com/rtqichen/torchdiffeq | MIT | Reference implementation of `odeint` and the O(1)-memory adjoint (Part 1) |
| `refs/ffjord` | https://github.com/rtqichen/ffjord | MIT | Reference FFJORD code for Hamed's Part 2 (CNF) |
| `refs/diffrax` | https://github.com/patrick-kidger/diffrax | Apache-2.0 | JAX solver engine used by all executed notebooks |

All three are shallow clones (`git clone --depth 1`) and are gitignored locally.
Their license files are preserved in the clones.

## Course and control-theory references

- CSC_51076_EP lecture notes and labs: Picard-Lindelof well-posedness (Lecture 1),
  Euler/RK45 on the double integrator and damped pendulum (Lab 0, HW1), learned
  one-step pendulum dynamics and rollout drift (Lab 2), direct methods and single
  shooting sensitivity (Lab 3), DP/HJB and multipliers as value gradients (Lab 4),
  Q-learning and fitted Q-iteration (Lab 6).
- Pontryagin, L. S., Mishchenko, E. F., Boltyanskii, V. G. and Gamkrelidze, R. V.
  (1962). *The Mathematical Theory of Optimal Processes.* Adjoint sensitivity
  foundation cited in Chen et al., Section 2 and Appendix B.
- Vanni, L., Bassi, G., Ben Nefla, K., Grossi, G., Notaro, A. and Porta, B. (2026).
  *[Re] Augmented neural ODEs.* ReScience C. Erratum behind the v6 Figure 3c fix.

## Visual template (Stage 3)

- `assets/Template_Warwick.pptx` in the backup, derived from the SlidesCarnival
  *Warwick* free PowerPoint template, Creative Commons Attribution 4.0 (CC-BY 4.0).
  Attribution will be honoured in the presentation submodule.

## Tooling

- UV-managed environment: `pyproject.toml` and `uv.lock` (JAX, diffrax, equinox,
  optax, SciPy, NumPy, matplotlib, Jupyter/nbconvert, ruff, pytest).
- The former workspace `final/` is preserved at `/var/tmp/opti-ai-final-backup.bak`
  (verified byte-for-byte before deletion) and seeds the Stage 3 submodule.
