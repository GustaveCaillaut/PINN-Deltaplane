# Step 4 — PINN with open boundary conditions (v3)

A last attempt at the pure PINN approach, with physically cleaner far-field boundary conditions. It continues the experiments of [3_PINN_failure_demo](../3_PINN_failure_demo/), replacing the over-constrained outer boundaries (full freestream velocity imposed everywhere) with open boundaries.

**Result:** the open boundaries do not change the conclusion. Without data, `CL` stays around 1e-3 at α = 5°; with XFOIL surface `Cp` data, `CL ≈ 0.75–0.79` (XFOIL: 0.799). See [Results](#results).

## Files

- `pinn_airfoil_openbc_lab_v3.py`  
  Main library: geometry, sampling, PINN model, Navier--Stokes residuals, open-boundary losses, Kutta term, optional XFOIL Cp supervision, diagnostics and plots.

- `run_pinn_openbc_suite_v3.py`  
  Experiment runner. It launches the unsupervised open-boundary PINN and, if a Cp CSV is provided, the mixed data+PDE versions.

- `run_pinn_openbc_suite_v3.sh`  
  Shell launcher for the runner.

- `results/`  
  Outputs of the `full` preset with XFOIL data:
  - `raw/`: one folder per case (config, history, diagnostics, plots) + `summary.csv`;
  - `logs/`: training log;
  - `postprocessed/`: same runs with extra field plots (pressure/velocity heatmaps, residual maps);
  - `smaller_eps/postprocessed`, `smaller_eps/postprocessed_small_grid`: a second run of the suite with `eps_parallel = 0.01` instead of 0.15 (the tolerance `ε` used to classify the side boundaries, see below); `postprocessed_small_grid` evaluates the field plots of the same models on a smaller grid.

## Boundary conditions in this version

Let

\[
\mathbf U_\infty = U(\cos\alpha, \sin\alpha)
\]

and let \(\mathbf n\) be the outward normal of a rectangular outer boundary.

The right boundary is special:

\[
p = 0 \quad \text{on } x=x_{\max}.
\]

No velocity condition is imposed on the right boundary.

On the other external boundaries, compute

\[
s = \widehat{\mathbf U}_\infty \cdot \mathbf n.
\]

Then:

- if \(s < -\varepsilon\): inflow, impose full velocity

\[
u = U\cos\alpha, \qquad v = U\sin\alpha.
\]

- if \(|s| \le \varepsilon\): nearly parallel side boundary, impose no normal flux

\[
\mathbf u\cdot\mathbf n = 0.
\]

- if \(s > \varepsilon\): outgoing non-right boundary, impose only the normal component

\[
\mathbf u\cdot\mathbf n = \mathbf U_\infty\cdot\mathbf n.
\]

This avoids the older over-constrained condition where the full freestream velocity was imposed on all four boundaries.

## Main cases

### `30_openBC_unsupervised_Re200`

Pure unsupervised PINN:

- PDE residuals in the fluid domain;
- boosted PDE residuals near the airfoil;
- no-slip on the airfoil;
- corrected open-boundary conditions;
- right pressure condition;
- no XFOIL data;
- no Kutta.

### `30_openBC_unsupervised_kutta_Re200`

Same as above, but with the local wake-tangency Kutta penalty.

### `30_openBC_unsupervised_Re1000`

Same as the pure open-boundary run, but with larger Reynolds number.
Included in `full` and `overnight`, not in `smoke`.

### `30_openBC_unsupervised_kutta_Re1000`

Same as above, with Kutta.

### `31_openBC_xfoilData_weakPDE_Re200`

Mixed data+PDE version:

- XFOIL surface Cp supervision;
- weak PDE residual;
- weak boundary and wall terms;
- corrected open boundaries;
- no Kutta.

The goal is to show whether the network can recover a lifting pressure distribution when guided by surface pressure data.

### `31_openBC_xfoilData_weakPDE_kutta_Re200`

Same as the mixed version, but with the Kutta wake-tangency term.

### `31_openBC_xfoilData_strongerPDE_Re200`

A stronger PDE regularization variant. This is useful to see whether the PDE terms conflict with the XFOIL surface data.
Included in `full` and `overnight`, not in `smoke`.

## Results

`CL` from pressure integration at α = 5° (`results/raw/summary.csv` and `results/smaller_eps/postprocessed/summary.csv`):

| Case | CL (ε = 0.15) | CL (ε = 0.01) |
|---|---|---|
| `30_openBC_unsupervised_Re200` | 0.0010 | 0.0007 |
| `30_openBC_unsupervised_kutta_Re200` | 0.0005 | 0.0001 |
| `30_openBC_unsupervised_Re1000` | 0.0009 | 0.0006 |
| `30_openBC_unsupervised_kutta_Re1000` | 0.0007 | 0.0001 |
| `31_openBC_xfoilData_weakPDE_Re200` | **0.789** | **0.785** |
| `31_openBC_xfoilData_weakPDE_kutta_Re200` | **0.754** | **0.784** |
| `31_openBC_xfoilData_strongerPDE_Re200` | **0.770** | **0.792** |

XFOIL reference: `CL = 0.799`.

This is what led to dropping the PDE loss altogether in [5_supervised_Cp_surrogate](../5_supervised_Cp_surrogate/).

## Commands

Smoke test:

```bash
python -u run_pinn_openbc_suite_v3.py \
  --preset smoke \
  --outdir runs_pinn_openbc_v3_smoke \
  --no-save-model
```

Full run without XFOIL data:

```bash
python -u run_pinn_openbc_suite_v3.py \
  --preset full \
  --outdir runs_pinn_openbc_v3_full
```

Full run with mixed data+PDE cases:

```bash
python -u run_pinn_openbc_suite_v3.py \
  --preset full \
  --outdir runs_pinn_openbc_v3_full_data \
  --cp-data-csv xfoil_cp_dataset_naca2412_dense_Re200k/xfoil_cp_dataset.csv
```

Shell launcher:

```bash
PRESET=full \
OUTDIR=runs_pinn_openbc_v3_full_data \
CPDATA=xfoil_cp_dataset_naca2412_dense_Re200k/xfoil_cp_dataset.csv \
./run_pinn_openbc_suite_v3.sh
```
