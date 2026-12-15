#!/usr/bin/env bash
# Run from repository root with requirements-train installed. No GPU or paid service.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads data checkpoints outputs
if [[ ! -f downloads/sources/teacher.zip ]]; then
    hf download goodfellovv/so101-puzzle-brain-act-data --repo-type dataset sources/teacher.zip --local-dir downloads
fi
run_training_module() {
    local module="$1"
    shift
    timeout 1200 python -u -m "training.$module" "$@"
}
if [[ "${1:-}" == "--pilot" ]]; then
    hf download facebook/dinov2-small model.safetensors config.json --local-dir downloads/dino
    run_training_module demonstrations
    run_training_module baseline --features
    run_training_module baseline
fi
run_training_module fit_motors
run_training_module downstream
run_training_module rollin 0 8
run_training_module rollin 8 16
run_training_module dagger
run_training_module train_turn
run_training_module rollin 0 8 D04
run_training_module rollin 8 16 D04
run_training_module vision_data
run_training_module release_data 0
run_training_module release_data 8
run_training_module high_carry
run_training_module train_place
run_training_module probe_release
run_training_module train_brain R08
run_training_module screen
run_training_module train_brain T10
