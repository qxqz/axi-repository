#!/usr/bin/bash

#SBATCH -J phase17r-car
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase17r-car.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase17_car"

# HuggingFace 캐시 경로 설정
export HF_HOME=/data/${USER}/.cache/huggingface
export TRANSFORMERS_OFFLINE=0

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 17 Resume: best_mae.pt에서 이어서 학습
CKPT="${REPO_ROOT}/outputs/checkpoints/phase17_car/best_mae.pt"

echo "Phase 17 Resume: Ep28 best_mae.pt에서 이어서 학습"
echo "Checkpoint: ${CKPT}"

python -u src/phase17_train.py \
    --split Training \
    --exp_name "phase17" \
    --resume "${CKPT}" \
    --resume_training

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 17 Resume 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase17_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 17 Resume Job Finished ========"
echo "Time: $(date)"
