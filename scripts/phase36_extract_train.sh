#!/usr/bin/bash

#SBATCH -J phase36-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase36-train.out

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

# 디렉토리 준비
mkdir -p "${LOCAL_ROOT}/phase36"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/phase36"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로
export HF_HOME="${LOCAL_ROOT}/hf_cache"
mkdir -p "${HF_HOME}"

# 기존 부분 결과가 repo에만 있으면 로컬로 복사 (resume용)
if [ ! -f "${LOCAL_ROOT}/phase36/descriptions_training.jsonl" ] && \
   [ -f "${REPO_ROOT}/outputs/phase36/descriptions_training.jsonl" ]; then
    cp "${REPO_ROOT}/outputs/phase36/descriptions_training.jsonl" "${LOCAL_ROOT}/phase36/"
    echo "Copied existing results from repo to local for resume"
fi

# Training 셋 전체 추출 (resume 모드)
python -u src/phase36_internvl3_extract.py \
    --config configs/base.yaml \
    --split Training \
    --output-dir "${LOCAL_ROOT}/phase36" \
    --num-frames 8 \
    --resume

EXIT_CODE=$?

# 결과 백업 (성공/실패 무관 — 부분 결과라도 백업)
if [ -f "${LOCAL_ROOT}/phase36/descriptions_training.jsonl" ]; then
    cp "${LOCAL_ROOT}/phase36/descriptions_training.jsonl" "${REPO_ROOT}/outputs/phase36/"
    echo "Backup completed (exit code: ${EXIT_CODE})"
fi

echo "======== Job Finished ========"
