#!/usr/bin/bash

#SBATCH -J phase13-car
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase13-car.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase13_car"

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 13 resume: best_mae.pt (Ep38, MAE=20.96, head_lr=1.5e-4)에서 이어서 학습
# optimizer/scheduler/epoch 완전 복원 → Ep39부터 재시작
RESUME_CKPT="/data/cyclamen/repos/202609/outputs/checkpoints/phase13_car/best_mae.pt"

echo "warm-start 체크포인트: ${RESUME_CKPT}"

python -u src/phase12_train.py --split Training --resume "${RESUME_CKPT}"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 13 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase13_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 13 Car Job Finished ========"
echo "Time: $(date)"
