#!/usr/bin/bash

#SBATCH -J phase7-hier-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase7-hier-debug.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints"

cd "${REPO_ROOT}/working_dir"
git pull

python -u src/phase7_train_hierarchical.py --debug --split Training

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

echo "======== Phase 7 Debug Job Finished ========"
echo "Time: $(date)"
