# Step 3 — Reproducible PINN failure study

A clean rewrite of the step 2 experiments as a single, reproducible suite. It shows why the pure PINN formulation does not produce a lifting airfoil, and why surface-pressure data fixes it.

## Files

| File | Role |
|---|---|
| `pinn_airfoil_failure_lab_v2.py` | Library: NACA 2412 geometry and surface quadrature, sampling, PINN model, Navier–Stokes residuals, boundary conditions, Kutta term, optional XFOIL `Cp` supervision, diagnostics and plots |
| `run_pinn_failure_suite_v2.py` | Runs every case of a preset (`smoke`, `full`, `overnight`) and writes a summary |
| `run_pinn_failure_suite_v2.sh` | Shell launcher |
| `pinn_airfoil_failure_reproduction_v2.ipynb` | Notebook that loads the results and walks through the interpretation |
| `runs_pinn_failure_v2_full/` | Results of the `full` preset (one folder per case + `summary.csv`, summary plots) |

## Results (`full` preset, α = 5°)

| Case | Description | CL (pressure) |
|---|---|---|
| `01_baseline_Re200` | Standard PINN, PDE + boundary conditions only | 0.0010 |
| `02_farCp_all_boundaries` | `Cp = 0` imposed on all external boundaries | 0.0010 |
| `03_outflowCp_right_top` | Pressure imposed only on outlet and top boundaries | 0.0007 |
| `04_fourier_Re200` | Fourier feature encoding | 0.0008 |
| `05_kutta_Re200` | Kutta-style penalty at the trailing edge | 0.0006 |
| `10_Re{200,1000,5000,20000}_pure` | Reynolds sweep, no Kutta | between -0.003 and 0.0007 |
| `11_Re{200,1000,5000,20000}_kutta` | Reynolds sweep with Kutta | between 0.0002 and 0.0008 |
| `20_xfoil_data_only_surface` | XFOIL surface `Cp` supervision only, no PDE | **0.792** |
| `21_xfoil_data_weakPDE` | XFOIL `Cp` supervision + weak PDE residual | **0.782** |

XFOIL reference at α = 5°: `CL = 0.799`.

The network can represent a lifting flow (cases 20–21), so the failure comes from the pure PINN formulation: it settles on a nearly symmetric, freestream-like solution instead of selecting the circulating, lifting one.

## Run

```bash
# quick check
python -u run_pinn_failure_suite_v2.py --preset smoke --outdir runs_pinn_failure_v2_smoke --no-save-model

# full suite, with the XFOIL data cases (see ../2_unsupervised_PINN/README.md to generate the CSV)
python -u run_pinn_failure_suite_v2.py --preset full --outdir runs_pinn_failure_v2_full \
  --cp-data-csv xfoil_cp_dataset_naca2412_dense_Re200k/xfoil_cp_dataset.csv
```

Without `--cp-data-csv`, the data cases (20, 21) are skipped.

Next step: [4_open_BC](../4_open_BC/).
