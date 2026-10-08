#!/usr/bin/bash

#SBATCH -J phase20-abl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase20-abl.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터
CKPT_P14="${REPO_ROOT}/outputs/checkpoints/phase14_car/best_mae.pt"
CKPT_P20="${REPO_ROOT}/outputs/checkpoints/phase20/best_mae.pt"

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/phase20"

cd "${REPO_ROOT}/working_dir"
git pull

echo ""
echo "======== Mode 1: Phase14 + Phase20 split ========"
python -u src/phase20_ablation.py \
    --mode fair_p14_on_p20split \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --ckpt_p14 "${CKPT_P14}" \
    --output_dir "${REPO_ROOT}/outputs/phase20"

echo ""
echo "======== Mode 2: Phase20 + Phase14 split ========"
python -u src/phase20_ablation.py \
    --mode fair_p20_on_p14split \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --ckpt_p20 "${CKPT_P20}" \
    --output_dir "${REPO_ROOT}/outputs/phase20"

echo ""
echo "======== Mode 3: Random head_neg baseline ========"
python -u src/phase20_ablation.py \
    --mode random_head_neg \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --ckpt_p14 "${CKPT_P14}" \
    --output_dir "${REPO_ROOT}/outputs/phase20"

EXIT_CODE=$?
echo ""
echo "======== 최종 결과 ========"
cat "${REPO_ROOT}/outputs/phase20/ablation_results.json" | python -m json.tool

echo "======== Job Finished ========"
