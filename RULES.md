# Binding Rules

> Course rules quoted verbatim from the former `final/RULES.md` (itself derived from
> Moodle CSC_51076_EP and `refs/Final_topics.pdf`), followed by the local workspace
> contract. Where each rule is honoured is stated explicitly.

## 1. Course rules (Moodle CSC_51076_EP)

- **Evaluation weight:** 40% of the final grade (`Course Evaluation`).
- **Presentation day:** December 9, 2026 (`option 1` 13:30-17:00 or `option 2` after 19:00 on the shared sheet).
- **Topic contract (`refs/Final_topics.pdf`, paper #1):** Chen, Rubanova, Bettencourt & Duvenaud (2018), *Neural Ordinary Differential Equations*, NeurIPS (difficulty: 2 stars). Required course bridge: *training through an ODE solver with the adjoint method, which is the costate / Lagrange multiplier of the dynamics*.
- **Late submissions:** not accepted.
- **Academic integrity / AI policy:** generative AI may be used for writing/formatting polish, never to solve the mathematical or coding problems for the team. All numerical claims must be traceable either to `refs/chen2018_neural_ode.pdf` (arXiv v6, Oct 2026) or to experiments written and verified by Team 4.

Additional Moodle rules carried over from `final/AGENTS.md`: grading is 60 % class
activities plus the 40 % group presentation; teams of 2 to 3 were decided by
18 November, one team per project; names, project and preferred time must be in the
shared Google Sheet; attendance is expected. Moodle specifies no file format, no
code repository, no written report, no talk duration and no upload slot for the
project: the graded object is the presentation. Any generative AI use must be
disclosed; see the disclosure in `README.md`.

## 2. Where each rule is honoured here

| Rule | Where honoured |
|---|---|
| 40 % group presentation, 9 December | `AGENTS.md` (local context), Stage 3 submodule |
| Mandatory adjoint / costate bridge | `nbs/01_adjoint_bridge_and_ode_net.ipynb` section 1 |
| Traceable numbers only | `nbs/figures_out/metrics.json`, checked by `scripts/verify_notebooks.py` |
| AI use disclosed | `README.md` and `SOURCES.md` |
| No late submissions, 2 December finish | `AGENTS.md` (local context) |

## 3. Workspace craft rules

- **UV-FIRST:** `uv sync` / `uv run` only, never pip. Python >= 3.12.
- **Notebooks own the science:** all mathematical and experimental logic lives in
  `nbs/*.ipynb`. `scripts/` is meta-code only: it executes, validates and exports.
- **64-bit JAX:** every notebook starts with `jax_enable_x64=True`, matching the
  course labs and making the `1e-8` gradient-equality tolerance meaningful.
- **Prose gate:** `sh scripts/check-dashes.sh` blocks LaTeX em/en dashes and tilde
  spacing; ASCII `-` and spaced connectors only. It runs first in `make check`.
- **One source of truth per concern:** `metrics.json` for numbers, the paper or a
  notebook cell for every claim, one notebook per part, no duplicated constants.
- **Never overwrite a teammate's work:** append, version, say who changed what.
- **Submodule boundary:** source PDFs and clones live in the parent repo's `refs/`;
  the Stage 3 presentation submodule keeps only figures/templates it consumes.
