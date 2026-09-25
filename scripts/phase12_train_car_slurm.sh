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

# Phase 13: Phase 10-3 best_feat_top3.pt (feat_acc=66.2%, MAE=23.70)에서 warm-start
# Phase 11/12 포화 우회 — LR Scheduler + Soft MAE 즉시 활성화 목적
CKPT_DIR_10=/data/cyclamen/repos/202609/outputs/checkpoints/phase10_3_car
RESUME_CKPT="${CKPT_DIR_10}/phase10_3_best.pt"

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
