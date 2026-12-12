#!/usr/bin/bash

#SBATCH -J phase37b-rag
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase37b-rag.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

# Conda 환경 활성화
source /data/$USER/anaconda3/bin/activate
conda activate axi
echo "Python: $(which python)"

# 경로 설정
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
PHASE36_OUT="${REPO_ROOT}/outputs/phase36"

# 디렉토리 준비
mkdir -p "${LOCAL_ROOT}/phase37b"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase37b"
mkdir -p "${REPO_ROOT}/outputs/phase37b"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로
export HF_HOME="${LOCAL_ROOT}/hf_cache"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HOME}"

# Phase 37b: InternVL3 텍스트 → RAG 유사 사례 검색
python -u src/phase35b_rag_retrieval.py \
    --train-jsonl "${PHASE36_OUT}/descriptions_training.jsonl" \
    --val-jsonl "${PHASE36_OUT}/descriptions_validation.jsonl" \
    --output-dir "${LOCAL_ROOT}/phase37b" \
    --checkpoint-dir "${REPO_ROOT}/outputs/checkpoints/phase37b" \
    --models minilm bge-m3 e5-large \
    --text-modes plain fielded \
    --embed-batch-size 64

EXIT_CODE=$?

# 결과 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/phase37b" ]; then
        cp -r "${LOCAL_ROOT}/phase37b/"* "${REPO_ROOT}/outputs/phase37b/" 2>/dev/null
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
