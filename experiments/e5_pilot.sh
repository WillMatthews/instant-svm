#!/usr/bin/env bash
# Run from repository root after downloading data/e5_pilot.jsonl.
set -eu
mkdir -p results checkpoints logs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
data=data/e5_pilot.jsonl
python - <<'PY'
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
model = Path(snapshot_download("willalexm/instant-svm", revision="3249bd02aaee5ea191ef8eb30143daae408c2231",
    allow_patterns=["config.json", "model.safetensors"]))
torch.save({"config": json.loads((model / "config.json").read_text()),
            "state_dict": load_file(model / "model.safetensors")}, "checkpoints/v2.pt")
PY
run_student() {
    local run="e5_$1"
    shift
    python -u -m instant_svm.train --no-public --synthetic-jsonl "$data" --device cuda \
        --init-checkpoint checkpoints/v2.pt --embed-model intfloat/e5-base-v2 --trainable-layers -1 \
        --cone-center --hidden-mult 0 --dropout 0.20 --delta-reg 0.02 --l2-weight 0.002 \
        --distill-weight 0.08 --n-pos 10 --n-hneg 10 --n-eneg 0 --lr 0.0001 --backbone-lr 0.000005 \
        --steps 300 --eval-every 150 --batch-size 32 --seed 42 --run-name "$run" \
        --metrics-out "results/$run.json" "$@" > "logs/$run" 2>&1
    tail -n 2 "logs/$run"
}
if [ ! -f checkpoints/teacher.npz ]; then
    python -u -m instant_svm.cross_encoder --jsonl "$data" --steps 1000 --tasks-per-step 12 \
        --output checkpoints/cross.pt --skip-bench > logs/teacher 2>&1
    python -u -m instant_svm.distill --jsonl "$data" --checkpoint checkpoints/cross.pt \
        --output checkpoints/teacher.npz --batch 256 > logs/cache 2>&1
fi
run_student baseline --augmentation none
run_student filtered --augmentation none --teacher-cache checkpoints/teacher.npz --teacher-filter
run_student unfiltered --augmentation none --teacher-cache checkpoints/teacher.npz
run_student family --augmentation none --family-prob 1
run_student paraphrase --augmentation none --paraphrase-weight 0.02
run_student complement --augmentation none --complement-weight 0.02
run_student consistency --augmentation none --paraphrase-weight 0.02 --complement-weight 0.02
run_student repaired --augmentation repaired
run_student legacy --augmentation legacy
python -u -m instant_svm.eval_families --jsonl "$data" --checkpoints checkpoints/v2.pt checkpoints/e5_*.pt \
    --cross-checkpoint checkpoints/cross.pt --output results/e5_families.json
