#!/usr/bin/bash

#SBATCH -J phase29-eval-pov
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase29-eval-pov.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

# Conda 환경
source /data/$USER/anaconda3/bin/activate
conda activate axi

# 경로
REPO_ROOT=/data/cyclamen/repos/202609
CKPT_DIR="${REPO_ROOT}/outputs/checkpoints"
OUTPUT_DIR="${REPO_ROOT}/outputs"

mkdir -p "${REPO_ROOT}/logs"
cd "${REPO_ROOT}/working_dir"

# ============================================================
# 1) Phase 14 + pov=1 (baseline 재확인)
# ============================================================
echo "======== Phase 14 + pov=1 (baseline) ========"
python -u src/phase10_eval.py \
    --ckpt "${CKPT_DIR}/phase14_car/best_mae.pt" \
    --split Validation \
    --object_id 0 \
    --pov 1 \
    --eval_out "${OUTPUT_DIR}/phase29_p14_pov1.json" \
    --batch_size 4

echo "======== Phase 14 pov=1 Done (exit=$?) ========"

# ============================================================
# 2) Phase 14 + pov=3 (3인칭)
# ============================================================
echo "======== Phase 14 + pov=3 ========"
python -u src/phase10_eval.py \
    --ckpt "${CKPT_DIR}/phase14_car/best_mae.pt" \
    --split Validation \
    --object_id 0 \
    --pov 3 \
    --eval_out "${OUTPUT_DIR}/phase29_p14_pov3.json" \
    --batch_size 4

echo "======== Phase 14 pov=3 Done (exit=$?) ========"

# ============================================================
# 3) Phase 25 + pov=3 (3인칭 + trajectory)
# ============================================================
echo "======== Phase 25 + pov=3 ========"
python -u src/phase10_eval.py \
    --ckpt "${CKPT_DIR}/phase25_car/best_mae.pt" \
    --split Validation \
    --object_id 0 \
    --pov 3 \
    --eval_out "${OUTPUT_DIR}/phase29_p25_pov3.json" \
    --batch_size 4

echo "======== Phase 25 pov=3 Done (exit=$?) ========"

# ============================================================
# 4) Phase 25 + pov=1 (1인칭 + trajectory, 참고용)
# ============================================================
echo "======== Phase 25 + pov=1 ========"
python -u src/phase10_eval.py \
    --ckpt "${CKPT_DIR}/phase25_car/best_mae.pt" \
    --split Validation \
    --object_id 0 \
    --pov 1 \
    --eval_out "${OUTPUT_DIR}/phase29_p25_pov1.json" \
    --batch_size 4

echo "======== Phase 25 pov=1 Done (exit=$?) ========"

echo "======== Job Finished ========"
