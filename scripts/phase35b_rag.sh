#!/usr/bin/bash

#SBATCH -J phase35b-rag
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase35b-rag.out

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
PHASE33_OUT="${REPO_ROOT}/outputs/phase33_v3"

# 디렉토리 준비
mkdir -p "${LOCAL_ROOT}/phase35b"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase35b"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로
export HF_HOME="${LOCAL_ROOT}/hf_cache"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HOME}"

# Phase 35b: RAG 유사 사례 검색
# 1차: MiniLM만 (빠른 확인), 2차에서 bge-m3, e5-large 추가
python -u src/phase35b_rag_retrieval.py \
    --train-jsonl "${PHASE33_OUT}/descriptions_training.jsonl" \
    --val-jsonl "${PHASE33_OUT}/descriptions_validation.jsonl" \
    --output-dir "${LOCAL_ROOT}/phase35b" \
    --checkpoint-dir "${REPO_ROOT}/outputs/checkpoints/phase35b" \
    --models minilm bge-m3 e5-large \
    --text-modes plain fielded \
    --embed-batch-size 64

EXIT_CODE=$?

# 결과 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/phase35b" ]; then
        cp -r "${LOCAL_ROOT}/phase35b/"* "${REPO_ROOT}/outputs/phase35b/" 2>/dev/null
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
