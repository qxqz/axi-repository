#!/usr/bin/bash

#SBATCH -J phase2-ifinder-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase2-ifinder-debug.out

echo "======== Phase 2 Debug Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "Time: $(date)"

# Conda environment activation
source /data/cyclamen/anaconda3/bin/activate
conda activate axi2

# HuggingFace 캐시를 로컬 디스크로 설정
export HF_HOME=/local_datasets/"${USER}"/hf_cache
export TRANSFORMERS_CACHE=/local_datasets/"${USER}"/hf_cache/transformers
export HF_DATASETS_CACHE=/local_datasets/"${USER}"/hf_cache/datasets

# Paths
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/"${USER}"/202609

# Directory setup
mkdir -p "${LOCAL_ROOT}"/data
mkdir -p "${LOCAL_ROOT}"/output
mkdir -p "${LOCAL_ROOT}"/temp
mkdir -p /local_datasets/"${USER}"/hf_cache
mkdir -p "${REPO_ROOT}"/logs
mkdir -p "${REPO_ROOT}"/outputs

cd "${REPO_ROOT}"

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

# Debug 실행: 50개 샘플만 처리하여 파싱 실패 원인 확인
echo "======== Running Phase 2 (DEBUG: 50 samples) ========"
python -u src/phase2_ifinder_extraction.py \
    --config configs/base.yaml \
    --output-dir "${REPO_ROOT}"/outputs \
    --sample-count 50

EXIT_CODE=$?

echo ""
echo "======== Job Result ========"
echo "Exit Code: ${EXIT_CODE}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Debug 결과 확인:"
    cat "${REPO_ROOT}"/outputs/ifinder_eval.json
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Phase 2 Debug Job Finished ========"
echo "Time: $(date)"
