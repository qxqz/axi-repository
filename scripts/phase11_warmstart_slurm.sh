#!/usr/bin/bash

#SBATCH -J phase11-car-ws
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase11-car-ws.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase11_car"

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 11 warm-start: Job 142595 best_mae.pt (Epoch 28, MAE=20.73, a_acc=0.5453)
WARMSTART_CKPT="${REPO_ROOT}/outputs/checkpoints/phase11_car/best_mae.pt"
echo "warm-start 체크포인트: ${WARMSTART_CKPT}"

python -u src/phase11_train.py --split Training --resume "${WARMSTART_CKPT}"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 11 warm-start 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase11_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 11 Car Warm-start Job Finished ========"
echo "Time: $(date)"
