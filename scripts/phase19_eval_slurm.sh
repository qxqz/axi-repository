#!/usr/bin/bash

#SBATCH -J phase19-hybrid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase19-hybrid.out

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
mkdir -p "${REPO_ROOT}/outputs/phase19_hybrid"

cd "${REPO_ROOT}/working_dir"
git pull

python -u src/phase19_eval.py \
    --split Validation \
    --data_root "${DATASET_ROOT}" \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --checkpoint "${CKPT}" \
    --output_dir "${REPO_ROOT}/outputs/phase19_hybrid" \
    --batch_size 4 \
    --num_workers 2

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 19 결과:"
    cat "${REPO_ROOT}/outputs/phase19_hybrid/phase19_summary.json"
fi

echo "======== Job Finished ========"
