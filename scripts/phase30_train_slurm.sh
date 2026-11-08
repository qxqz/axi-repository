#!/usr/bin/bash

#SBATCH -J phase30-resume
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase30-train.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

# Conda 환경
source /data/$USER/anaconda3/bin/activate
conda activate axi

# 경로
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
TRAJ_CACHE="${LOCAL_ROOT}/ego_traj_cache_Training.npy"

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase30_car"

cd "${REPO_ROOT}/working_dir"

# 캐시 존재 확인
if [ ! -f "${TRAJ_CACHE}" ]; then
    echo "ERROR: trajectory 캐시 없음: ${TRAJ_CACHE}"
    echo "phase30_preprocess.sh를 먼저 실행하세요."
    exit 1
fi

echo "Trajectory 캐시: $(ls -lh ${TRAJ_CACHE})"

# ============================================================
# Phase 30 학습
# ============================================================
CKPT_DIR="${REPO_ROOT}/outputs/checkpoints/phase30_car"
RESUME_CKPT="${CKPT_DIR}/best_mae.pt"

if [ -f "${RESUME_CKPT}" ]; then
    echo "Resume from: ${RESUME_CKPT}"
    python -u src/phase30_train.py \
        --traj_cache "${TRAJ_CACHE}" \
        --resume "${RESUME_CKPT}"
else
    echo "No checkpoint found, starting from scratch"
    python -u src/phase30_train.py \
        --traj_cache "${TRAJ_CACHE}"
fi

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "학습 완료"
else
    echo "학습 실패 (exit=${EXIT_CODE})"
fi

echo "======== Job Finished ========"
