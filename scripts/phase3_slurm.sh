#!/usr/bin/bash

#SBATCH -J phase3-priority-detection
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase3-priority.out

echo "======== Phase 3 Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

# Conda environment activation
source /data/cyclamen/anaconda3/bin/activate
conda activate axi2

# ultralytics 설치 (미설치 시)
python -c "import ultralytics" 2>/dev/null || {
    echo "ultralytics 미설치 → 설치 중..."
    pip install ultralytics --quiet
}

# Paths
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/"${USER}"/202609

# Directory setup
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
echo ""

echo "======== Running Phase 3 ========"
python -u src/phase3_priority_pipeline.py \
    --config configs/base.yaml \
    --output-dir "${REPO_ROOT}"/outputs

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Phase 3 평가 결과:"
    cat "${REPO_ROOT}"/outputs/phase3_eval.json
fi

echo "======== Phase 3 Job Finished ========"
echo "Time: $(date)"
