# Step 2 — Unsupervised PINN around a NACA 2412 (v1 → v8)

Iterative attempts to learn the steady incompressible Navier–Stokes flow around a NACA 2412 airfoil with a Physics-Informed Neural Network, and to recover lift by integrating the predicted surface pressure.

**Main finding:** without surface-pressure data, every variant converges to an almost non-lifting solution: at α = 5°, `CL` stays between ~1e-5 and 0.04, versus ≈ 0.38 for the analytical reference and ≈ 0.8 for XFOIL. As soon as XFOIL `Cp` data is added (v7, v8), realistic lift appears.

## Common conventions

- Chord `c = 1`, airfoil centered at `x = 0`: leading edge at `x = -0.5`, trailing edge at `x = +0.5`.
- Freestream from left to right: `U∞ = U (cos α, sin α)`.
- From v3 on, the network outputs `(u, v, Cp)` and the pressure is `p = q·Cp` with `q = ½U²`.
- Lift is computed from pressure only: `F = -∮ Cp n ds` (viscous drag is not included).

## Versions

| Version | Idea | Result (α = 5°) |
|---|---|---|
| **v1** | Parametric PINN `f(x, y, U, α) → (u, v, p)`, small domain, Re ≈ 50 | PDE and boundary losses are small, but `CL ≈ 0.037`, almost independent of α (0.007 at -15°, 0.041 at 15°) (`diag_pinn_v1/`) |
| **v2** | Near-wall collocation points, stronger incompressibility, PDE curriculum, optional LBFGS | `CL ≈ 1.7e-3` |
| **v3** | Fixed case `f(x, y)`, outputs `Cp`, `Cp = 0` on the far field. `v3_1` adds a weak global CL loss; `v3_2` removes it; `v3_3` sweeps U and ν | With the CL loss: `CL ≈ 0.37` (the target is forced). Without it: `CL ≈ 1e-3`, for every U/ν tested |
| **v4** | Larger domain `[-4, 6] × [-3, 3]`, inflow/outflow boundaries chosen from the freestream direction, no CL loss, Re = 200 | Lift not recorded: the run crashed while writing `summary.json` (only the plots in `runs_v4_fixed/` are complete) |
| **v5** | Pressure fixed at a single gauge point instead of `Cp = 0` on whole boundaries | `CL ≈ -2e-4` |
| **v6** | Fourier feature encodings (5 variants, including Re = 400) | CL below 1e-4 in magnitude for all variants |
| **v7** | One script for all branches: fixed α / parametric α / parametric (α, U), Kutta-style loss, sparse XFOIL `Cp` data | Pure and Kutta-only: `CL ≈ -2e-5`. With XFOIL data (fixed case): `CL ≈ 0.64`. Data + Kutta diverged (NaN) |
| **v8** | α-parametric PINN with XFOIL data and a corrected Kutta condition (wake tangency instead of `Cp_upper = Cp_lower`); Reynolds sweep 200 → 20000 | With data (`run/run1`): `CL(5°)` between 0.25 (Re = 20 000) and 0.76; the data + Kutta run produced no valid coefficients. Without data (`results_kutta`, Re sweep in `run/run2`): CL below 1e-3 in magnitude at every Re |

## Layout

```text
v1/   pinn_v1.py (training), diagnose_pinn_airfoil_v1.py, visualize_wing_pinn_v1.py, diag_pinn_v1/
v2/   train_pinn_airfoil_v2.py, runs_pinn_airfoil_v2/
v3/   v3_1/, v3_2/, v3_3/   one training script + results each
v4/   train_pinn_airfoil_v4_fixed.py, run.bat, runs_v4_fixed/
v5/   train_pinn_airfoil_v5_gauge.py, run.bat, runs_v5_gauge/
v6/   train_pinn_airfoil_v6_fourier.py, run.bat, runs_v6_*/
v7/   train_pinn_airfoil_v7.py, generate_xfoil_cp_dataset.py, xfoil_command_example.sh, results/runs_v7_*/
v8/   train_pinn_airfoil_v8_alpha_data_kutta.py, run_kutta.sh, results_kutta/,
      run/run1/ (short runs with data), run/run2/ (Reynolds sweep, pure vs Kutta)
```

Each run folder contains a `summary.txt` / `summary.json`, the alpha sweep (`alpha_sweep.csv`) when relevant, and plots: losses, surface `Cp`, `Cp` jump, pressure/velocity fields.

## XFOIL data

v7 and v8 use surface `Cp` distributions generated with [XFOIL](https://web.mit.edu/drela/Public/web/xfoil/). The datasets are not versioned. Regenerate them with:

```bash
cd v7
python generate_xfoil_cp_dataset.py --alphas="-15,-10,-5,0,5,10,15" --re=200000 \
  --outdir=xfoil_cp_dataset_naca2412_full
```

`xfoil` must be on the `PATH` (or pass `--xfoil-cmd`).

## Run

Each version is a standalone script with `argparse` options, for example:

```bash
cd v8
python train_pinn_airfoil_v8_alpha_data_kutta.py --help
bash run_kutta.sh
```

Next step: [3_PINN_failure_demo](../3_PINN_failure_demo/), a clean, reproducible version of these experiments.
