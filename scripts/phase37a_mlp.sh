#!/usr/bin/bash

#SBATCH -J phase37a-mlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase37a-mlp.out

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
mkdir -p "${LOCAL_ROOT}/phase37a"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase37a"
mkdir -p "${REPO_ROOT}/outputs/phase37a"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로
export HF_HOME="${LOCAL_ROOT}/hf_cache"
mkdir -p "${HF_HOME}"

# Validation JSONL 존재 확인
if [ ! -f "${PHASE36_OUT}/descriptions_validation.jsonl" ]; then
    echo "ERROR: Validation JSONL not found: ${PHASE36_OUT}/descriptions_validation.jsonl"
    exit 1
fi

# Phase 37a: InternVL3 텍스트 임베딩 → MLP 과실비율 회귀
python -u src/phase35_train_text.py \
    --train-jsonl "${PHASE36_OUT}/descriptions_training.jsonl" \
    --val-jsonl "${PHASE36_OUT}/descriptions_validation.jsonl" \
    --output-dir "${LOCAL_ROOT}/phase37a" \
    --checkpoint-dir "${REPO_ROOT}/outputs/checkpoints/phase37a" \
    --epochs 100 \
    --batch-size 64 \
    --lr 1e-3

EXIT_CODE=$?

# 결과 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/phase37a" ]; then
        cp -r "${LOCAL_ROOT}/phase37a/"* "${REPO_ROOT}/outputs/phase37a/" 2>/dev/null
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
