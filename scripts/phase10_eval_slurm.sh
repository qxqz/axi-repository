#!/usr/bin/bash

#SBATCH -J phase10-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 0-4
#SBATCH -o logs/%A-phase10-eval.out

echo "======== Job Started (EVAL) ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609

mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"
git pull

# Validation split 전체 eval — phase10_best.pt 기준
python -u src/phase10_eval.py \
    --ckpt "${REPO_ROOT}/outputs/checkpoints/phase10_car/phase10_best.pt" \
    --split Validation

EXIT_CODE=$?
echo "Exit Code: ${EXIT_CODE}"
echo "======== Phase 10 Eval Finished ========"
echo "Time: $(date)"
