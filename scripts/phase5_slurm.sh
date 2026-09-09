#!/usr/bin/bash

#SBATCH -J phase5-progress-matching
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase5-progress-matching.out

echo "======== Phase 5 Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

source /data/$USER/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609

mkdir -p ${REPO_ROOT}/logs
mkdir -p ${REPO_ROOT}/outputs

cd ${REPO_ROOT}/working_dir
git pull origin main

echo ""
echo "======== Running Phase 5 (전체) ========"
python -u src/phase5_progress_matching.py \
    --config configs/base.yaml \
    --output-dir ${REPO_ROOT}/outputs

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Phase 5 평가 결과:"
    cat ${REPO_ROOT}/outputs/phase5_eval.json

    echo ""
    echo "Backing up results..."
    cp ${REPO_ROOT}/outputs/phase5_output.json ${REPO_ROOT}/outputs/
    cp ${REPO_ROOT}/outputs/phase5_eval.json ${REPO_ROOT}/outputs/
    echo "Backup completed"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 5 Job Finished ========"
echo "Time: $(date)"
