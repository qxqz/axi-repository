#!/usr/bin/bash

#SBATCH -J phase10-car-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 0-4
#SBATCH -o logs/%A-phase10-car-debug.out

echo "======== Job Started (DEBUG) ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase10_car"

cd "${REPO_ROOT}/working_dir"
git pull

# 디버그 모드: 100샘플, 3 epoch — FocalLoss / Curriculum / WeightedSampler 동작 확인
python -u src/phase10_train.py --split Training --debug

EXIT_CODE=$?
echo "Exit Code: ${EXIT_CODE}"
echo "======== Phase 10 Debug Finished ========"
echo "Time: $(date)"
