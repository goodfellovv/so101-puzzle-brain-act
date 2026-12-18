#!/usr/bin/env bash
# Run in a fresh checkout. No prior checkpoint, ACT weights or test episodes are needed.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads data/pixel checkpoints outputs/pixel
if ! test -f downloads/pixel-training.zip; then
    curl -fL https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/pixel-act/pixel/pixel-training.zip -o downloads/pixel-training.zip
fi
echo 'f58f3015b67da57a75360b8be9482996ee7d24b793e879892cde3f07148f16f5  downloads/pixel-training.zip' | sha256sum --check
python -m zipfile -e downloads/pixel-training.zip .
if [[ "${REGENERATE:-0}" == 1 ]]; then
    timeout 240 python -u -m training.pixel_data
    timeout 90 python -u -m training.pixel_hold
    timeout 150 python -u -m training.pixel_board
fi
timeout 480 python -u -m training.pixel_eyes
timeout 180 python -u -m training.pixel_grasp
timeout 240 python -u -m training.pixel_motor
timeout 240 python -u -m training.pixel_servo
timeout 240 python -u -m training.pixel_probe checkpoints/pixel-act.pt
timeout 180 python -u -m training.pixel_brain
timeout 300 python -u pixel_trial.py checkpoints/pixel-v1.pt
timeout 110 python -u -m training.pixel_feedback
timeout 90 python -u -m training.pixel_stall checkpoints/pixel-v2.pt
timeout 180 python -u -m training.pixel_order
timeout 180 python -u -m training.pixel_v3
timeout 90 python -u -m training.pixel_stall checkpoints/pixel-v3.pt
for i in 0 1; do
    timeout 300 python -u pixel_trial.py checkpoints/pixel-v3.pt "$i"
    cp outputs/pixel/dev.npz "outputs/pixel/v3dev$i.npz"
done
timeout 60 python -u -m training.pixel_diagnose
timeout 240 python -u -m training.pixel_verify
timeout 240 python -u -m training.pixel_smooth
timeout 90 python -u -m training.pixel_stall checkpoints/pixel-v4.pt
for i in 1 2; do
    timeout 300 python -u pixel_trial.py checkpoints/pixel-v4.pt "$i"
    cp outputs/pixel/dev.npz "outputs/pixel/v4dev$i.npz"
done
timeout 130 python -u -m training.pixel_focus
