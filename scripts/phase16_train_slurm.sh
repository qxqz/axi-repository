#!/usr/bin/bash

#SBATCH -J phase16-car
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase16-car.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase16_car"

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 16: Spatial Context Feature Fusion
# Phase 14 best_mae.pt에서 warm-start (spatial_proj만 random init)
# OrdinalLoss 비활성화 (w_ord=0.0)
CKPT="${REPO_ROOT}/outputs/checkpoints/phase14_car/best_mae.pt"

echo "Phase 16: Spatial Context (bbox feature fusion) — warm-start from Phase14"
echo "Checkpoint: ${CKPT}"

python -u src/phase16_train.py \
    --split Training \
    --exp_name "phase16" \
    --resume "${CKPT}"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 16 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase16_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 16 Car Job Finished ========"
echo "Time: $(date)"
