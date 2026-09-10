#!/usr/bin/bash

#SBATCH -J phase6-train-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-1
#SBATCH -o logs/%A-phase6-train-debug.out

echo "======== Phase 6 Train Debug Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints"
mkdir -p "${LOCAL_ROOT}"

cd "${REPO_ROOT}/working_dir"
git pull origin main

echo ""
echo "======== Running Phase 6 Train (Debug 100샘플, 3 epoch) ========"
python -u src/phase6_train_classifier.py \
    --config configs/base.yaml \
    --debug \
    --output-dir "${REPO_ROOT}/outputs" \
    --batch-size 4

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Phase 6 Debug 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase6_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 6 Train Debug Job Finished ========"
echo "Time: $(date)"
