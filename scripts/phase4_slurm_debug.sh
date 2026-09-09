#!/usr/bin/bash

#SBATCH -J phase4-feature-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase4-feature-debug.out

echo "======== Phase 4 Debug Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

source /data/cyclamen/anaconda3/bin/activate
conda activate axi2

python -c "import ultralytics" 2>/dev/null || {
    echo "ultralytics 미설치 → 설치 중..."
    pip install ultralytics --quiet
}

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/"${USER}"/202609

mkdir -p "${LOCAL_ROOT}"/output
mkdir -p "${REPO_ROOT}"/logs
mkdir -p "${REPO_ROOT}"/outputs

cd "${REPO_ROOT}"

if [ ! -d "${REPO_ROOT}/working_dir" ]; then
    git clone . working_dir
    cd working_dir
else
    cd working_dir
    git pull origin main
fi

echo ""
echo "======== Environment Info ========"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python -c "import ultralytics; print('ultralytics:', ultralytics.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
echo ""

echo "======== Running Phase 4 (DEBUG: 20 samples) ========"
python -u src/phase4_feature_scoring.py \
    --config configs/base.yaml \
    --output-dir "${REPO_ROOT}"/outputs \
    --sample-count 20

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Phase 4 Debug 결과:"
    cat "${REPO_ROOT}"/outputs/phase4_eval.json
fi

echo "======== Phase 4 Debug Job Finished ========"
echo "Time: $(date)"
