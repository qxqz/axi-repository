#!/usr/bin/bash

#SBATCH -J phase15a-car
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase15a-car.out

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
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase15a_car"

cd "${REPO_ROOT}/working_dir"
git pull

# 실험 A: FocalLoss + OrdinalLoss (regression head 없음)
# warm-start: Phase 14 best_mae.pt (Ep37, MAE=19.82)
RESUME_CKPT="${REPO_ROOT}/outputs/checkpoints/phase14_car/best_mae.pt"

echo "Phase 15-A: FocalLoss + OrdinalLoss (sigma=1.5, w_ord=0.3)"
echo "warm-start: ${RESUME_CKPT}"

python -u src/phase15_train.py \
    --split Training \
    --resume "${RESUME_CKPT}" \
    --exp_name "phase15a"

EXIT_CODE=$?
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Phase 15-A 최종 평가 결과:"
    cat "${REPO_ROOT}/outputs/phase15a_car_eval.json"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 15-A Car Job Finished ========"
echo "Time: $(date)"
