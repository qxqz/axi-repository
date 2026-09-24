#!/usr/bin/bash

#SBATCH -J phase12-car-v3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase12-car-v3.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase12_car"

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 12 v2: Job 143426 타임아웃 후 best_mae.pt (Ep23, MAE=29.88)부터 재시작
# optimizer/scheduler/epoch 상태 완전 복원
CKPT_DIR=/data/cyclamen/repos/202609/outputs/checkpoints/phase12_car
RESUME_CKPT="${CKPT_DIR}/best_mae.pt"

echo "resume 모드: ${RESUME_CKPT}"

python -u src/phase12_train.py --split Training --resume "${RESUME_CKPT}"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 12 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase12_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 12 Car v2 (cold-start) Job Finished ========"
echo "Time: $(date)"
