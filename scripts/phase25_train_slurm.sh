#!/usr/bin/bash

#SBATCH -J phase25-traj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase25-traj.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"

# Conda 환경 활성화
source /data/$USER/anaconda3/bin/activate
conda activate axi

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"

# 경로
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

# 디렉토리 설정
mkdir -p "${LOCAL_ROOT}/data"
mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${LOCAL_ROOT}/temp"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs"
mkdir -p "${REPO_ROOT}/outputs/checkpoints/phase25_car"

cd "${REPO_ROOT}/working_dir"

# git 최신화
git pull origin main 2>/dev/null || true

# 실행
python -u src/phase25_train.py

EXIT_CODE=$?

# 백업
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/output" ]; then
        cp -r "${LOCAL_ROOT}/output/"* "${REPO_ROOT}/outputs/" 2>/dev/null || true
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
echo "End: $(date)"
