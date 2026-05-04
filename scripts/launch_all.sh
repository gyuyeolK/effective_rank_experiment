#!/usr/bin/env bash
# launch_all.sh - run the full (C) measurement matrix.
#
# Usage:
#   bash scripts/launch_all.sh                     # run everything sequentially on this node
#   bash scripts/launch_all.sh seed0               # run only seed 0
#   bash scripts/launch_all.sh muon                # run vanilla Muon ablation only
#   GPUS=4 bash scripts/launch_all.sh seed0_ddp    # DDP on 4 GPUs
#
# Estimated wall-clock per run (124M, 50k iters, A100):
#   single A100 80GB:           ~12 hours
#   4xA100 80GB (DDP):          ~3.5 hours
#   8xA100 80GB (DDP):          ~2 hours
# Total for 3 seeds + 1 Muon ablation: ~14h on 4xA100, ~8h on 8xA100.

set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
GPUS=${GPUS:-1}
TASK=${1:-all}

run_single() {
    local cfg=$1
    echo "=== Running $cfg (single GPU) ==="
    $PYTHON scripts/train.py --config "$cfg"
}

run_ddp() {
    local cfg=$1
    echo "=== Running $cfg (DDP, $GPUS GPUs) ==="
    torchrun --standalone --nproc_per_node="$GPUS" scripts/train.py --config "$cfg" --ddp
}

run_one() {
    local cfg=$1
    if [[ "$GPUS" -gt 1 ]]; then
        run_ddp "$cfg"
    else
        run_single "$cfg"
    fi
}

case "$TASK" in
    seed0)        run_one configs/124M_muon2_seed0.yaml ;;
    seed1)        run_one configs/124M_muon2_seed1.yaml ;;
    seed2)        run_one configs/124M_muon2_seed2.yaml ;;
    muon)         run_one configs/124M_muon_seed0.yaml ;;
    all)
        for cfg in configs/124M_muon2_seed0.yaml \
                   configs/124M_muon2_seed1.yaml \
                   configs/124M_muon2_seed2.yaml \
                   configs/124M_muon_seed0.yaml; do
            run_one "$cfg"
        done
        ;;
    *) echo "Unknown task: $TASK" >&2; exit 1 ;;
esac

echo
echo "=== Done. Now run analysis: ==="
echo "$PYTHON scripts/analyze.py \\"
echo "    --run-dir runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \\"
echo "    --out-dir plots/124M_muon2"
echo
echo "And the ablation comparison:"
echo "$PYTHON scripts/compare_precond.py \\"
echo "    --muon2-runs runs/124M_muon2_seed0 runs/124M_muon2_seed1 runs/124M_muon2_seed2 \\"
echo "    --muon-runs  runs/124M_muon_seed0 \\"
echo "    --out-dir plots/124M_compare"
