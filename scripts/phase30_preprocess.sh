#!/usr/bin/bash

#SBATCH -J phase30-preprocess
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase30-preprocess.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

# Conda 환경
source /data/$USER/anaconda3/bin/activate
conda activate axi

# 경로
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${LOCAL_ROOT}"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"

# ============================================================
# Training split 전처리
# ============================================================
echo "======== Training split ego trajectory 추출 ========"
python -u src/phase30_preprocess.py \
    --split Training \
    --output "${LOCAL_ROOT}/ego_traj_cache_Training.npy" \
    --stride 3

EXIT_CODE=$?
echo "======== Training preprocess Done (exit=${EXIT_CODE}) ========"

if [ ${EXIT_CODE} -ne 0 ]; then
    echo "Training 전처리 실패"
    exit ${EXIT_CODE}
fi

# ============================================================
# Validation split 전처리 (eval용)
# ============================================================
echo "======== Validation split ego trajectory 추출 ========"
python -u src/phase30_preprocess.py \
    --split Validation \
    --output "${LOCAL_ROOT}/ego_traj_cache_Validation.npy" \
    --stride 3

EXIT_CODE=$?
echo "======== Validation preprocess Done (exit=${EXIT_CODE}) ========"

echo "======== Job Finished ========"
