#!/usr/bin/bash

#SBATCH -J phase22-bbox
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase22-bbox.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase22_car"

cd "${REPO_ROOT}/working_dir"
git pull

python -u src/phase22_train.py \
    --split Training

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "학습 완료"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
