#!/usr/bin/bash

#SBATCH -J phase33-vlm-extract
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase33-vlm-extract.out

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
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

# 디렉토리 준비
mkdir -p "${LOCAL_ROOT}/phase33_v3"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/phase33_v3"

cd "${REPO_ROOT}/working_dir"

# HuggingFace 캐시를 로컬 디스크로 (다운로드 속도 최적화)
export HF_HOME="${LOCAL_ROOT}/hf_cache"
mkdir -p "${HF_HOME}"

# 소규모 테스트 (100샘플) — v2 프롬프트 품질 비교
python -u src/phase33_vlm_extract.py \
    --config configs/base.yaml \
    --split Training \
    --output-dir "${LOCAL_ROOT}/phase33_v3_v2" \
    --max-samples 100 \
    --num-frames 8

EXIT_CODE=$?

# 결과 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/phase33_v3" ]; then
        cp -r "${LOCAL_ROOT}/phase33_v3/"* "${REPO_ROOT}/outputs/phase33_v3/"
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
    # 실패해도 부분 결과 백업
    if [ -f "${LOCAL_ROOT}/phase33_v3/descriptions_training.jsonl" ]; then
        cp "${LOCAL_ROOT}/phase33_v3/descriptions_training.jsonl" "${REPO_ROOT}/outputs/phase33_v3/"
        echo "Partial backup completed"
    fi
fi

echo "======== Job Finished ========"
