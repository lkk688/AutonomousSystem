#!/bin/bash
# Train CenterPoint on KITTI and evaluate it on the validation split. Submit from the directory
# that contains the ad_stack package:
#   KITTI_ROOT=/path/to/kitti PYTHON=/path/to/env/bin/python sbatch scripts/train_centerpoint.sbatch
# BEAMS="64 32 16" trains a model that also copes with sparser sensors.
# The environment needs PyTorch, NumPy, SciPy and PyYAML. A resubmitted job resumes.
#SBATCH --job-name=centerpoint
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
: "${KITTI_ROOT:?set KITTI_ROOT}" "${PYTHON:=python3}" "${RUN:=runs/centerpoint}"
export KITTI_ROOT OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PYTHON" -m ad_stack.nn.train_centerpoint --out "$RUN" --epochs "${EPOCHS:-80}" --workers 9 \
    --beams ${BEAMS:-64}
cat > "$RUN/eval.yaml" <<YAML
beams: [64, 32, 16]
detection: {detector3d: {name: centerpoint, params: {weights: $PWD/$RUN/centerpoint_kitti.pth}}}
YAML
"$PYTHON" -m ad_stack.evaluate_detection "$RUN/eval.yaml" --frames 0 --jobs 4
