#!/usr/bin/bash

#SBATCH -J phase5-cv-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-1
#SBATCH -o logs/%A-phase5-cv-debug.out

echo "======== Phase 5 CV Debug Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p ${REPO_ROOT}/logs
mkdir -p ${LOCAL_ROOT}

cd ${REPO_ROOT}/working_dir
git pull origin main

echo ""
echo "======== Running Phase 5 CV (Debug 50샘플) ========"
python -u src/phase5_progress_matching.py \
    --config configs/base.yaml \
    --mode cv \
    --sample-count 50 \
    --output-dir ${REPO_ROOT}/outputs

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Phase 5 CV Debug 평가 결과:"
    cat ${REPO_ROOT}/outputs/phase5_cv_eval.json
fi

echo "======== Phase 5 CV Debug Job Finished ========"
echo "Time: $(date)"
