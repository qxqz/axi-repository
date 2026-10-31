#!/usr/bin/bash

#SBATCH -J phase26-rag-index
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase26-rag-index.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

# Conda
source /data/$USER/anaconda3/bin/activate
conda activate axi

# Paths
REPO_ROOT=/data/cyclamen/repos/202609/working_dir

cd ${REPO_ROOT}
git pull

# 1. 인덱스 빌드
echo "======== Building RAG Index ========"
python -u src/rag/kb_indexer.py

EXIT_CODE=$?

if [ ${EXIT_CODE} -ne 0 ]; then
    echo "Index build failed with exit code: ${EXIT_CODE}"
    exit ${EXIT_CODE}
fi

# 2. 검색 품질 평가
echo "======== Evaluating Retrieval ========"
python -u src/rag/eval_retrieval.py

echo "======== Job Finished ========"
