#!/usr/bin/bash

#SBATCH -J phase31-resume
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase31-resume.out

echo "======== Job Started ========"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"

source /data/${USER}/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609/working_dir
LOCAL_ROOT=/local_datasets/${USER}/202609

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}"

# HuggingFace 캐시: local disk 사용 (NFS 부하 방지)
export HF_HOME="${LOCAL_ROOT}/hf_cache"
export TRANSFORMERS_CACHE="${LOCAL_ROOT}/hf_cache"
mkdir -p "${HF_HOME}"

# Phase 31 best_feat_acc checkpoint에서 resume (epoch 21~)
python -u src/phase17_train.py \
    --exp_name phase31 \
    --resume /data/cyclamen/repos/202609/outputs/checkpoints/phase31_car/best_feat_acc.pt

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "학습 완료"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
