#!/usr/bin/bash

#SBATCH -J phase27-rag-e2e
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase27-rag-e2e.out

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

echo "======== RAG E2E Evaluation ========"
export CUDA_LAUNCH_BLOCKING=1
python -u src/rag/eval_e2e.py \
    --clip_ckpt "/data/cyclamen/repos/202609/outputs/checkpoints/clip_stage1/clip_accident_best.pt" \
    --sf_ckpt "/data/cyclamen/repos/202609/outputs/checkpoints/phase10_car/phase10_best.pt" \
    --data_root "${DATASET_ROOT}" \
    --split Validation \
    --top_k_feat 3 \
    --top_k_rag 5

EXIT_CODE=$?

if [ ${EXIT_CODE} -ne 0 ]; then
    echo "E2E evaluation failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
