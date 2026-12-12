# Step 1 — Analytical model + first MLP

First step of the project: validate the whole **Python → ONNX → Unreal** pipeline on a trivial problem before doing any physics-informed learning.

## What it does

An analytical "teacher" gives lift and drag coefficients as a function of the angle of attack:

```text
CL(α) = CL_max · tanh(CL_slope · α / CL_max)
CD(α) = CD0 + k · CL(α)² + CD_flat · sin²(α)

CL_slope = 4.5, CL_max = 1.2, CD0 = 0.08, k = 0.08, CD_flat = 0.8
```

A small MLP (1 → 64 → 64 → 64 → 2, tanh) is trained to reproduce `α ↦ (CL, CD)` on α ∈ [-80°, 80°], then exported to ONNX and loaded in Unreal through NNE to drive the hang glider.

This step is not a PINN: it only checks training, export, import and runtime inference.

## Files

| File | Role |
|---|---|
| `v0/analytical_mlp_v0.py` | Generates the analytical dataset, trains the MLP, saves `aero_mlp.pt` and exports `aero_mlp.onnx` |
| `v0/make_onnx_from_v0.py` | Re-exports a saved checkpoint to ONNX |
| `v0/aero_mlp_v0.pt`, `v0/aero_mlp_v0.onnx` | Trained model (the ONNX file is the one used in `Content/DL/aero_mlp.onnx`) |

## Run

```bash
cd v0
python analytical_mlp_v0.py
```

Next step: [2_unsupervised_PINN](../2_unsupervised_PINN/).
