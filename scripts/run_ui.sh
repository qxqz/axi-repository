#!/usr/bin/bash
# 교통사고 과실비율 추정 UI 실행 스크립트
# GPU worker node에서 실행: srun -p batch_ugrad_advisor_x -w moana-u3 --gres=gpu:1 --pty bash
# 이후 이 스크립트를 실행하거나 직접 python 명령 사용

source /data/${USER}/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609
CKPT_PATH="${1:-${REPO_ROOT}/outputs/checkpoints/phase10_car/phase10_best.pt}"
PORT="${2:-7860}"

echo "======== UI 시작 ========"
echo "CKPT: ${CKPT_PATH}"
echo "PORT: ${PORT}"
echo "접속 주소: http://$(hostname):${PORT}"

cd "${REPO_ROOT}"
python src/ui/app.py \
    --ckpt "${CKPT_PATH}" \
    --port "${PORT}" \
    --host 0.0.0.0

echo "======== UI 종료 ========"
