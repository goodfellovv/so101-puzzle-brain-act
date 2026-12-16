#!/usr/bin/env bash
# Training and development only. No random acceptance runs.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads data/vla checkpoints outputs/vla
hf download goodfellovv/so101-puzzle-brain-act hierarchy/H15.pt cpu/skills/T10.npz cpu/skills/P06.npz --revision h15-baseline --local-dir downloads
cp downloads/hierarchy/H15.pt downloads/cpu/skills/{T10,P06}.npz checkpoints/
hf download goodfellovv/so101-puzzle-brain-act-data --repo-type dataset sources/skills.zip --revision h15-baseline --local-dir downloads
python -m zipfile -e downloads/sources/skills.zip .
hf download cointegrated/rubert-tiny2 --revision e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt --local-dir downloads/rubert
timeout 600 python -u -m training.hand_views
timeout 180 python -u -m training.fit_hand
timeout 600 python -u -m training.language
timeout 360 python -u -m training.progress
timeout 240 python -u -m training.reasoning
timeout 240 python -u -m training.neighbors
timeout 240 python -u -m training.context_motor
timeout 120 python -u -m training.package_vla
timeout 600 python -u -m training.check_vla VLA2
timeout 480 python -u -m training.check_vla VLA2 --dev 1 --cases priority --full
