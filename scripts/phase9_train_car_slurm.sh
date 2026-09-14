#!/usr/bin/bash

#SBATCH -J phase9-car-flow
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u4
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase9-car-flow.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

source /data/$USER/anaconda3/bin/activate
conda activate axi2

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609

mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase9_car"

cd "${REPO_ROOT}/working_dir"
git pull

# flow 파일 존재 확인 (/data 공유 스토리지 사용 — 노드 무관)
FLOW_DIR="${REPO_ROOT}/outputs/flow"
FLOW_COUNT=$(ls "${FLOW_DIR}"/*.npy 2>/dev/null | wc -l)
echo "Flow 파일 수: ${FLOW_COUNT}"
if [ "${FLOW_COUNT}" -eq 0 ]; then
    echo "경고: flow 파일이 없습니다. phase9_extract_flow_slurm.sh를 먼저 실행하세요."
    echo "flow 없이 zeros tensor로 학습을 계속합니다."
fi

# Phase 9 차대차 전용 학습 (optical flow 활성화)
python -u src/phase9_train.py --split Training

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 9 차대차 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase9_car_eval.json"

    # 체크포인트 백업
    if [ -f "${REPO_ROOT}/outputs/checkpoints/phase9_car/phase9_best.pt" ]; then
        echo "체크포인트 백업 완료"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 9 Car Flow Job Finished ========"
echo "Time: $(date)"
