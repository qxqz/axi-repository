#!/usr/bin/bash

#SBATCH -J phase24-clip
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase24-clip.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase24_car"

cd "${REPO_ROOT}/working_dir"
git pull

# torch 2.5 + transformers 호환: pytorch_model.bin 로드 허용
export TRANSFORMERS_ALLOW_UNSAFE_DESERIALIZATION=1

python -u src/phase24_train.py \
    --split Training

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "학습 완료"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
