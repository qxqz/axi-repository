#!/usr/bin/bash

#SBATCH -J train-final
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-train-final.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

# Conda 환경 활성화
source /data/$USER/anaconda3/bin/activate
conda activate axi
echo "Python: $(which python)"

# 경로 설정
REPO_ROOT=/data/cyclamen/repos/202609

cd "${REPO_ROOT}/working_dir"

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/final"
mkdir -p "${REPO_ROOT}/outputs/final"

# 학습 실행
python -u src/train.py --config configs/phase20_slowfast_fair.yaml

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "학습 완료"
else
    echo "학습 실패 (exit code: ${EXIT_CODE})"
fi

echo "======== Job Finished ========"
