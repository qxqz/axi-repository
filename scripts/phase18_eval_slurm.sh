#!/usr/bin/bash

#SBATCH -J phase18-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase18-eval.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/phase18_eval"

cd "${REPO_ROOT}/working_dir"
git pull

# Phase 18: Fact-Based Pipeline 평가
python -u src/phase18_eval.py \
    --split Validation \
    --dataset_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --rules_path configs/rules.json \
    --yolo_model yolov8n.pt \
    --output_dir "${REPO_ROOT}/outputs/phase18_eval"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 18 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase18_eval/phase18_eval_summary.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 18 Eval Job Finished ========"
echo "Time: $(date)"
