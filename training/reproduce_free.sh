#!/usr/bin/env bash
# From the project root after installing requirements-train.txt.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads data/vla3 checkpoints
hf download goodfellovv/so101-puzzle-brain-act --revision vla2-release vla/VLA2.pt cpu/skills/T10.npz --local-dir downloads
cp downloads/vla/VLA2.pt downloads/cpu/skills/T10.npz checkpoints/
hf download goodfellovv/so101-puzzle-brain-act-data --repo-type dataset --revision vla2-release hierarchy/training.zip --local-dir downloads
python -m zipfile -e downloads/hierarchy/training.zip .
timeout 300 python -u -m training.free_views
timeout 240 python -u -m training.free_grasp
timeout 240 python -u -m training.free_vision
timeout 240 python -u -m training.radial
timeout 120 python -u -m training.package_free
timeout 120 python -u -m training.free_grasp --raised
timeout 240 python -u -m training.radial --raised
timeout 120 python -u -m training.package_free --raised
timeout 240 python -u -m training.free_skills --raised
timeout 600 python -u -m training.free_loop --name VLA3R
timeout 120 python -u -m training.orientation_sweep checkpoints/VLA3R.pt
