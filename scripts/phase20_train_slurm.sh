#!/usr/bin/bash

#SBATCH -J phase20-neg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase20-neg.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터
CKPT="${REPO_ROOT}/outputs/checkpoints/phase14_car/best_mae.pt"

mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase20"
mkdir -p "${REPO_ROOT}/outputs/phase20"

cd "${REPO_ROOT}/working_dir"
git pull

python -u src/phase20_train.py \
    --split Training \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --resume "${CKPT}" \
    --checkpoint_dir "${REPO_ROOT}/outputs/checkpoints/phase20" \
    --output_dir "${REPO_ROOT}/outputs/phase20" \
    --epochs 30 \
    --batch_size 4 \
    --lr 1e-3

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 20 결과:"
    cat "${REPO_ROOT}/outputs/phase20/phase20_summary.json" | python -m json.tool
fi

echo "======== Job Finished ========"
