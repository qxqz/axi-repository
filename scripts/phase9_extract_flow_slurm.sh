#!/usr/bin/bash

#SBATCH -J phase9-extract-flow
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-12
#SBATCH -o logs/%A-phase9-extract-flow.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${LOCAL_ROOT}/flow"
mkdir -p "${REPO_ROOT}/logs"

cd "${REPO_ROOT}/working_dir"
git pull

echo "======== RAFT 전처리 시작 ========"
echo "출력 경로: ${LOCAL_ROOT}/flow"

# Training 분할 전처리 (차대차 전용, object_id=0)
python -u src/preprocess/extract_flow.py \
    --dataset_root /data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터 \
    --mapping_path configs/mapping.json \
    --hierarchy_path configs/hierarchy.json \
    --output_dir "${LOCAL_ROOT}/flow" \
    --split Training \
    --object_id 0 \
    --t_fast 32 \
    --flow_size 48 \
    --resume

EXIT_CODE=$?
echo "======== Training 전처리 완료 (exit=${EXIT_CODE}) ========"

if [ "${EXIT_CODE}" -eq 0 ]; then
    # Validation 분할도 전처리
    python -u src/preprocess/extract_flow.py \
        --dataset_root /data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터 \
        --mapping_path configs/mapping.json \
        --hierarchy_path configs/hierarchy.json \
        --output_dir "${LOCAL_ROOT}/flow" \
        --split Validation \
        --object_id 0 \
        --t_fast 32 \
        --flow_size 48 \
        --resume

    EXIT_CODE=$?
    echo "======== Validation 전처리 완료 (exit=${EXIT_CODE}) ========"
fi

echo "저장된 파일 수: $(ls ${LOCAL_ROOT}/flow/*.npy 2>/dev/null | wc -l)"
echo "디스크 사용량: $(du -sh ${LOCAL_ROOT}/flow 2>/dev/null)"

echo "======== Job Finished ========"
echo "Time: $(date)"
echo "Exit Code: ${EXIT_CODE}"
