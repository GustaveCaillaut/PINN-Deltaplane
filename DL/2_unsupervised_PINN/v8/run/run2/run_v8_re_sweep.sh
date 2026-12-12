#!/usr/bin/env bash
set -u

export PYTHONUNBUFFERED=1

PYTHON=${PYTHON:-python}
SCRIPT="train_pinn_airfoil_v8_alpha_data_kutta.py"

LOGDIR="logs_v8_re_sweep"
mkdir -p "$LOGDIR"

DIAG_ARGS=(
  --diag-alphas=-10,-5,0,5,10,15
  --sweep-alphas=-15,-10,-5,0,5,10,15
)

COMMON_SHORT=(
  --adam-steps 8000
  --lbfgs-steps 100
  --warmup-steps 300
  --lr 2e-4
  --n-f 2048
  --n-near 2048
  --n-boundary 1024
  --n-wall 512
  --n-data 2048
  --n-kutta 256
  --print-every 250
  --lbfgs-print-every 25
  --fourier-mode multiscale
  --fourier-n-freqs 16
  --fourier-scale 1.0
)

PHYSICS=(
  --w-pde 1
  --w-div 5
  --w-near-pde 10
  --w-near-div 20
  --w-wall 50
  --w-inflow-vel 10
  --w-pressure-gauge 1
  --w-outflow-cp 0
  --w-far-cp 0
)

run_and_log() {
  local name="$1"
  shift

  echo ""
  echo "============================================================"
  echo "RUNNING: $name"
  echo "============================================================"
  echo ""

  "$@" 2>&1 | tee "$LOGDIR/${name}.log"

  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    echo "WARNING: run '$name' failed with status $status"
    echo "Continuing..."
  fi
}

run_case() {
  local re_name="$1"
  local nu="$2"

  echo ""
  echo "############################################################"
  echo "Testing $re_name with nu=$nu"
  echo "############################################################"

  run_and_log "v8_${re_name}_pure" \
    "$PYTHON" -u "$SCRIPT" \
      --outdir "runs_v8_re_sweep_${re_name}_pure" \
      --U 2 \
      --nu "$nu" \
      --alpha-min-deg -15 \
      --alpha-max-deg 15 \
      --alpha-sampling range \
      --w-data 0 \
      --w-kutta 0 \
      "${COMMON_SHORT[@]}" \
      "${PHYSICS[@]}" \
      "${DIAG_ARGS[@]}"

  run_and_log "v8_${re_name}_kutta" \
    "$PYTHON" -u "$SCRIPT" \
      --outdir "runs_v8_re_sweep_${re_name}_kutta" \
      --U 2 \
      --nu "$nu" \
      --alpha-min-deg -15 \
      --alpha-max-deg 15 \
      --alpha-sampling range \
      --w-data 0 \
      --w-kutta 1 \
      --w-kutta-tangent 1 \
      --w-wake-recovery 0 \
      "${COMMON_SHORT[@]}" \
      "${PHYSICS[@]}" \
      "${DIAG_ARGS[@]}"
}

# Re = U / nu avec U = 2
# Re 200    -> nu = 0.01
# Re 1000   -> nu = 0.002
# Re 5000   -> nu = 0.0004
# Re 20000  -> nu = 0.0001

run_case "Re200" "0.01"
run_case "Re1000" "0.002"
run_case "Re5000" "0.0004"
run_case "Re20000" "0.0001"

echo ""
echo "============================================================"
echo "RE SWEEP FINISHED"
echo "============================================================"
echo "Logs in: $LOGDIR"
echo ""
echo "Main files to inspect:"
echo "  runs_v8_re_sweep_*/alpha_sweep.csv"
echo "  runs_v8_re_sweep_*/alpha_sweep_CL.png"
echo "  runs_v8_re_sweep_*/surface_Cp_alpha_p5p0.png"
echo "  runs_v8_re_sweep_*/losses.png"
echo "============================================================"
