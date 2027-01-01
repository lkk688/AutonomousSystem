#!/bin/bash
# Evaluate the surround-view models. Submit from the directory that contains ad_stack, with the
# variables of config/surround_nuscenes.yaml set, for example:
#   sbatch scripts/evaluate_surround.sbatch config/surround_nuscenes.yaml --scenes 0 --jobs 3
# Compiled CUDA operators only run on the GPU generation they were built for.
#SBATCH --job-name=surround
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${AD_MMDET3D_PYTHON:?}" -u -m ad_stack.evaluate_surround "$@"
