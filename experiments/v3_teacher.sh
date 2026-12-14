#!/usr/bin/env bash
set -eu
mkdir -p data checkpoints results logs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 INSTANT_SVM_GPU_FRACTION=0.9 HF_HUB_DISABLE_XET=1
python -u -m experiments.v3_prepare
python -u -m instant_svm.cross_encoder --jsonl data/pool.jsonl --steps 3000 --tasks-per-step 16 --skip-bench --output checkpoints/teacher.pt
python -u -m instant_svm.distill --jsonl data/pool.jsonl --checkpoint checkpoints/teacher.pt --batch 384 --output checkpoints/teacher.npz
python experiments/teacher_pairs.py data/pool.jsonl checkpoints/teacher.npz > results/v3_pairs.json
