#!/usr/bin/env bash
# Run in a separate clone. Only synthetic training and development data are used.
set -euo pipefail
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p downloads checkpoints data/transfer outputs/transfer
curl -fL https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/vla3-release/free/VLA3R.pt -o checkpoints/VLA3R.pt
echo 'dd2402b4b62340a7c75f3723f324890a382cffccc5274a00b4a1c9a6c676d059  checkpoints/VLA3R.pt' | sha256sum -c
curl -fL https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/vla3-release/free/training.zip -o downloads/vla3-training.zip
echo 'ab6af7eb1a61cd41dfedc45e01e64172c04d974a570df62ff587ea480cd6d2ea  downloads/vla3-training.zip' | sha256sum -c
python -m zipfile -e downloads/vla3-training.zip .
timeout 480 python -u -m training.mount_estimator
timeout 75 python -u -m training.domain_entry
timeout 110 python -u -m training.domain_carry --source S03
timeout 140 python -u -m training.domain_space --source S06
timeout 650 python -u -m training.domain_clear_test
timeout 600 python -u -m training.domain_loop --model S07 --group tabletop --out runs/transfer-S08
curl -fL https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/vla2-release/vla/training.zip -o downloads/vla2-training.zip
echo 'd2d4da941561f52ec948a4159a423a6c7ea1b102a27772231fdbd244f58890e2  downloads/vla2-training.zip' | sha256sum -c
python -m zipfile -e downloads/vla2-training.zip .
timeout 65 python -u -m training.domain_progress
timeout 560 python -u -m training.domain_loop --model S09 --group tabletop --out runs/transfer-S09
timeout 35 python -u -m training.domain_contacts
timeout 135 python -u -m training.domain_probe --model S10 --groups close --out outputs/transfer/S10.json
timeout 520 python -u -m training.domain_loop --model S10 --group tabletop --out runs/transfer-S10
timeout 65 python -u -m training.domain_priority
timeout 525 python -u -m training.domain_loop --model S11 --group tabletop --out runs/transfer-S11
timeout 65 python -u -m training.domain_side
timeout 160 python -u -m training.domain_pairs S12
timeout 600 python -u -m training.domain_loop --model S12 --group tabletop --out runs/transfer-S12
timeout 90 python -u -m training.domain_budget
timeout 90 python -u -m training.domain_feedback
timeout 600 python -u -m training.domain_loop --model S14 --group tabletop --out runs/transfer-S14
timeout 65 python -u -m training.domain_pauses
timeout 165 python -u -m training.domain_pairs S15
timeout 600 python -u -m training.domain_loop --model S15 --group tabletop --out runs/transfer-S15
timeout 600 python -u -m training.domain_loop --model S15 --group tabletop --start 6 --out runs/transfer-S15-extra
timeout 130 python -u -m training.domain_lift
timeout 185 python -u -m training.domain_loop --model S16 --group tabletop --start 6 --count 1 --out runs/transfer-S16
timeout 130 python -u -m training.domain_occupied --source S16
timeout 130 python -u -m training.domain_loop --model S17 --group tabletop --start 8 --count 1 --out runs/transfer-S17-probe
timeout 1000 python -u -m training.domain_loop --model S17 --group tabletop --count 12 --out runs/transfer-S17
timeout 650 python -u -m training.mount_estimator --full
timeout 150 python -u -m training.domain_pair_render
timeout 90 python -u -m training.domain_dual
timeout 1650 python -u -m training.domain_loop --model S19 --group tabletop --start 12 --count 6 --full --out runs/transfer-S19
timeout 240 python -u -m training.domain_recall
timeout 65 python -u -m training.domain_recall --export
for index in 13 17 12; do
    timeout 320 python -u -m training.domain_loop --model S20 --group tabletop --start "$index" --count 1 --full --out "runs/transfer-S20-$index"
done
timeout 800 python -u -m training.domain_loop --model S20 --group tabletop --start 14 --count 3 --full --out runs/transfer-S20-14
