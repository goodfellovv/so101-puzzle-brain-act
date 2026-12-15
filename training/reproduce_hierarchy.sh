#!/usr/bin/env bash
# From the project root with requirements-train installed. No acceptance trials.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads data/hierarchy checkpoints outputs
hf download goodfellovv/so101-puzzle-brain-act cpu/skills/T10.npz cpu/skills/P06.npz --local-dir downloads
cp downloads/cpu/skills/{T10,P06}.npz checkpoints/
hf download goodfellovv/so101-puzzle-brain-act-data --repo-type dataset sources/skills.zip --local-dir downloads
python -m zipfile -e downloads/sources/skills.zip .
hf download facebook/dinov2-small model.safetensors config.json --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 --local-dir downloads/dino
timeout 360 python -u -m training.transfer
timeout 240 python -u -m training.probe_act
timeout 600 python -u -m training.collect_views
timeout 180 python -u -c 'from training.vision_data import cache; cache()'
timeout 600 python -u -m training.eyes
timeout 360 python -u -m training.executive
timeout 120 python -u -m training.compose
timeout 900 python -u -m training.interaction H14
timeout 180 python -u -m training.empty_grip checkpoints/H14.pt 86611
timeout 300 python -u -m training.aggregate
timeout 180 python -u -m training.empty_grip checkpoints/H15.pt 86612
timeout 900 python -u -m training.interaction H15
