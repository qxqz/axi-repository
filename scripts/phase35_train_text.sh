#!/usr/bin/bash

#SBATCH -J phase35-text-regr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase35-text-regr.out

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
mkdir -p "${LOCAL_ROOT}/phase35"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase35"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로
export HF_HOME="${LOCAL_ROOT}/hf_cache"
mkdir -p "${HF_HOME}"

# Validation JSONL 존재 확인
if [ ! -f "${PHASE33_OUT}/descriptions_validation.jsonl" ]; then
    echo "ERROR: Validation JSONL not found: ${PHASE33_OUT}/descriptions_validation.jsonl"
    echo "Phase 33 Validation 추출이 먼저 완료되어야 합니다."
    exit 1
fi

# Phase 35: 텍스트 임베딩 → 과실비율 회귀
python -u src/phase35_train_text.py \
    --train-jsonl "${PHASE33_OUT}/descriptions_training.jsonl" \
    --val-jsonl "${PHASE33_OUT}/descriptions_validation.jsonl" \
    --output-dir "${LOCAL_ROOT}/phase35" \
    --checkpoint-dir "${REPO_ROOT}/outputs/checkpoints/phase35" \
    --epochs 100 \
    --batch-size 64 \
    --lr 1e-3

EXIT_CODE=$?

# 결과 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/phase35" ]; then
        cp -r "${LOCAL_ROOT}/phase35/"* "${REPO_ROOT}/outputs/phase35/" 2>/dev/null
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
