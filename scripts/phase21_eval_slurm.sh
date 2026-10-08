#!/usr/bin/bash

#SBATCH -J phase21-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase21-eval.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/phase21"

cd "${REPO_ROOT}/working_dir"
git pull

echo ""
echo "======== Phase 21: ObjectTracker ON ========"
python -u src/phase21_eval.py \
    --split Validation \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --rules_path configs/rules.json \
    --output_dir "${REPO_ROOT}/outputs/phase21"

echo ""
echo "======== Phase 18 baseline: ObjectTracker OFF ========"
python -u src/phase21_eval.py \
    --split Validation \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --rules_path configs/rules.json \
    --output_dir "${REPO_ROOT}/outputs/phase21_baseline" \
    --no_object_tracker

echo "======== Job Finished ========"
