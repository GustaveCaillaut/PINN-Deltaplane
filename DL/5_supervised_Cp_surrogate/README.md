# Step 5 — Supervised Cp surrogate (final model, v9)

The final model used in Unreal. Since the pure PINN never recovered lift (steps 2–4), this step drops the PDE loss and learns the surface pressure directly from XFOIL data.

## Model

```text
input  = [x, y, side, sin(α), cos(α)]     side = +1 upper surface, -1 lower surface
output = Cp
```

- MLP with Fourier features on the inputs, trained on XFOIL `Cp` distributions for a NACA 2412 at Re = 200 000, α ∈ [-25°, 25°] (101 angles, 16 160 surface points, 85/15 train/validation split).
- At runtime, the airfoil surface is sampled and the pressure is integrated:

```text
F_coeff = -Σ Cp_i · n_i · Δs_i
F       = ½ ρ U² · chord · F_coeff        (2D, per unit span)
```

Lift comes from this integration. Pressure drag is computed too, but it is only part of the total drag, so drag is handled by a simple analytical model in Unreal.

## Results

Two trainings are kept:

| Run | Network | Validation Cp RMSE | Validation Cp MAE |
|---|---|---|---|
| `v9_results/runs_v9_cp_surrogate_Re200k` | width 192, depth 5, 24 Fourier freqs | 0.89 | 0.083 |
| `runs_v9_cp_surrogate_Re200k_smooth_no_pt_onnx/...smooth` | width 128, depth 4, 8 Fourier freqs (scale 0.5) | **0.034** | **0.019** |

The first run fits the training set but has large validation outliers (max error ≈ 16 on `Cp`). The smaller, smoother network generalizes much better.

`alpha_sweep_compare.csv` compares the integrated `CL` and pressure drag of the model with the integrated XFOIL data for every angle. In the attached-flow range the error on `CL` stays around 0.01–0.03 (for example α = 5°: model 0.805, XFOIL 0.799).

## Files

| File | Role |
|---|---|
| `train.py` | Training, alpha sweep, `Cp` plots and ONNX export |
| `cp_surrogate_v9.onnx` | Exported model, identical to `Content/DL/cp_surrogate_v9.onnx` used by the Unreal component `AeroNNComponentV2` |
| `alpha_sweep_compare.csv` | Model vs XFOIL integrated coefficients, α = -25° → 25° |
| `*/cp_plots/` | Predicted vs XFOIL `Cp` per angle |

## Run

```bash
python train.py --help
python train.py --csv xfoil_cp_dataset_naca2412_dense_Re200k/xfoil_cp_dataset.csv
```

The XFOIL dataset is not versioned; see [2_unsupervised_PINN](../2_unsupervised_PINN/README.md#xfoil-data) to regenerate it.

## Limitations

- Valid only for the NACA 2412 at Re = 200 000 and inside the training angle range.
- No reliable post-stall behavior: XFOIL itself is unreliable there (see the spikes in `alpha_sweep_compare.csv` beyond ±15°).
- Drag is not predicted from shear stress.
