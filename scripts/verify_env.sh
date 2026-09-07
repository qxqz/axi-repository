#!/bin/bash

#SBATCH -J verify-env-202609
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-0:30:00
#SBATCH -o logs/%A-verify-env.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo ""

# Conda environment activation
source /data/$USER/anaconda3/bin/activate
conda activate axi

echo "Conda environment: $CONDA_DEFAULT_ENV"
echo ""

# Paths
REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

# Directory setup
mkdir -p ${LOCAL_ROOT}/data
mkdir -p ${LOCAL_ROOT}/output
mkdir -p ${LOCAL_ROOT}/temp
mkdir -p ${REPO_ROOT}/logs
mkdir -p ${REPO_ROOT}/outputs

cd ${REPO_ROOT}

echo "======== Environment Check ========"

# Python 스크립트로 검증
python -u << 'EOF'
import sys
import json
import torch
from pathlib import Path

# 1. GPU 확인
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"GPU 0: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("")

# 2. 데이터셋 로딩 확인
sys.path.insert(0, '/data/cyclamen/repos/202609/working_dir/src')

try:
    from data.dataset_loader import load_dataset, get_sample_info
    from pathlib import Path

    dataset_root = "/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터"
    exclude_list = "/data/cyclamen/repos/car-accident-analysis/config/exclude_samples.json"

    print("Checking dataset directory structure...")
    dataset_path = Path(dataset_root)
    training_path = dataset_path / "1.Training"
    video_path = training_path / "영상_extracted"
    label_path = training_path / "라벨_extracted"

    if video_path.exists():
        video_count = len(list(video_path.glob("*.mp4")))
        print(f"Video directory exists: {video_count} videos found")
    else:
        print(f"ERROR: Video directory not found: {video_path}")
        sys.exit(1)

    if label_path.exists():
        label_count = len(list(label_path.glob("*.json")))
        print(f"Label directory exists: {label_count} labels found")
    else:
        print(f"ERROR: Label directory not found: {label_path}")
        sys.exit(1)

    print("Dataset structure verified!")
    print("")

except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. 로컬 디렉토리 확인
local_root = "/local_datasets/cyclamen/202609"
print(f"Local dir created: {local_root}")
print(f"  data: {Path(local_root) / 'data'} (exists: {(Path(local_root) / 'data').exists()})")
print(f"  output: {Path(local_root) / 'output'} (exists: {(Path(local_root) / 'output').exists()})")
print("")

print("======== All checks passed ========")

EOF

EXIT_CODE=$?

# Backup logic
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Job completed successfully"
    # 결과 파일 백업 (선택적)
    if [ -d ${LOCAL_ROOT}/output ]; then
        cp -r ${LOCAL_ROOT}/output/* ${REPO_ROOT}/outputs/ 2>/dev/null || true
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
    exit ${EXIT_CODE}
fi

echo "======== Job Finished ========"
