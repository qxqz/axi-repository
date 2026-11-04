#!/usr/bin/bash

#SBATCH -J phase28-rag-enrich
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase28-rag-enrich.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

# Conda
source /data/$USER/anaconda3/bin/activate
conda activate axi

# Paths
REPO_ROOT=/data/cyclamen/repos/202609/working_dir
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

cd ${REPO_ROOT}
git pull

mkdir -p ${REPO_ROOT}/logs

COMMON_ARGS="--clip_ckpt /data/cyclamen/repos/202609/outputs/checkpoints/clip_stage1/clip_accident_best.pt \
  --sf_ckpt /data/cyclamen/repos/202609/outputs/checkpoints/phase10_car/phase10_best.pt \
  --data_root ${DATASET_ROOT} \
  --split Validation \
  --top_k_feat 3 \
  --top_k_rag 5"

export CUDA_LAUNCH_BLOCKING=1

# 1. Baseline (none, top1) — 기존과 동일
echo "======== Mode: none + top1 (baseline) ========"
python -u src/rag/eval_e2e.py ${COMMON_ARGS} --ablation none --aggregate top1
echo "======== baseline Done (exit=$?) ========"

# 2. weighted_avg만
echo "======== Mode: none + weighted_avg ========"
python -u src/rag/eval_e2e.py ${COMMON_ARGS} --ablation none --aggregate weighted_avg
echo "======== weighted_avg Done (exit=$?) ========"

# 3. enrich_query만
echo "======== Mode: none + enrich ========"
python -u src/rag/eval_e2e.py ${COMMON_ARGS} --ablation none --enrich_query --aggregate top1
echo "======== enrich Done (exit=$?) ========"

# 4. enrich + weighted_avg (둘 다)
echo "======== Mode: none + enrich + weighted_avg ========"
python -u src/rag/eval_e2e.py ${COMMON_ARGS} --ablation none --enrich_query --aggregate weighted_avg
echo "======== both Done (exit=$?) ========"

# 5. full_gt + enrich + weighted_avg (상한선 확인)
echo "======== Mode: full_gt + enrich + weighted_avg ========"
python -u src/rag/eval_e2e.py ${COMMON_ARGS} --ablation full_gt --enrich_query --aggregate weighted_avg
echo "======== full_gt_both Done (exit=$?) ========"

echo "======== Job Finished ========"
