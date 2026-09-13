#!/usr/bin/bash

#SBATCH -J phase8-topk-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase8-topk-eval.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/topk_eval"

cd "${REPO_ROOT}/working_dir"

python -u src/phase8_topk_eval.py

EXIT_CODE=$?

echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Top-K eval 결과:"
    cat "${REPO_ROOT}/outputs/topk_eval/topk_eval.json"
else
    echo "Job 실패 (exit code: ${EXIT_CODE})"
fi

echo "======== Job Finished ========"
