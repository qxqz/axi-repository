#!/usr/bin/bash

#SBATCH -J phase2-ifinder-extraction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-12:00:00
#SBATCH -o logs/%A-phase2-ifinder.out

echo "======== Phase 2 Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "Time: $(date)"

# Conda environment activation
source /data/"${USER}"/anaconda3/bin/activate
conda activate axi

# HuggingFace 캐시를 로컬 디스크로 설정 (더 빠른 접근)
export HF_HOME=/local_datasets/"${USER}"/hf_cache
export TRANSFORMERS_CACHE=/local_datasets/"${USER}"/hf_cache/transformers
export HF_DATASETS_CACHE=/local_datasets/"${USER}"/hf_cache/datasets

# Paths
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/"${USER}"/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

# Directory setup
mkdir -p "${LOCAL_ROOT}"/data
mkdir -p "${LOCAL_ROOT}"/output
mkdir -p "${LOCAL_ROOT}"/temp
mkdir -p /local_datasets/"${USER}"/hf_cache
mkdir -p "${REPO_ROOT}"/logs
mkdir -p "${REPO_ROOT}"/outputs

cd "${REPO_ROOT}"

# Check if working_dir exists
if [ ! -d "${REPO_ROOT}/working_dir" ]; then
    echo "Cloning repository to working_dir..."
    git clone . working_dir
    cd working_dir
else
    echo "Using existing working_dir..."
    cd working_dir
    git pull origin main
fi

echo ""
echo "======== Environment Info ========"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
echo ""

# Execution
echo "======== Running Phase 2 ========"
python -u src/phase2_ifinder_extraction.py \
    --config configs/base.yaml \
    --output-dir "${REPO_ROOT}"/outputs

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

# Backup logic
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${REPO_ROOT}"/outputs ]; then
        ls -lah "${REPO_ROOT}"/outputs/
        echo "Results are ready at: ${REPO_ROOT}/outputs/"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 2 Job Finished ========"
echo "Time: $(date)"
