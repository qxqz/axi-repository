#!/bin/bash

#SBATCH -J phase1-descriptions
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 0-2:00:00
#SBATCH -o logs/%A-phase1-descriptions.out

echo "======== Phase 1: Generate Descriptions ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo ""

# Conda environment activation
source /data/$USER/anaconda3/bin/activate
conda activate axi

echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"
echo ""

# Paths
REPO_ROOT=/data/cyclamen/repos/202609/working_dir
LOCAL_ROOT=/local_datasets/$USER/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

# Directory setup
mkdir -p ${LOCAL_ROOT}/phase1
mkdir -p ${REPO_ROOT}/logs
mkdir -p ${REPO_ROOT}/outputs

cd ${REPO_ROOT}

echo "======== Environment Setup ========"
echo "Repo root: ${REPO_ROOT}"
echo "Output dir: ${REPO_ROOT}/outputs"
echo ""

# Python 스크립트 실행
python -u src/phase1_generate_descriptions.py \
    --config configs/base.yaml \
    --use-mock \
    --sample-count 100 \
    --output-dir ${REPO_ROOT}/outputs

EXIT_CODE=$?

echo ""
echo "======== Job Summary ========"
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Status: SUCCESS"

    # 결과 파일 확인
    if [ -f ${REPO_ROOT}/outputs/phase1_generated_descriptions.json ]; then
        echo "Output file: outputs/phase1_generated_descriptions.json"
        LINES=$(wc -l < ${REPO_ROOT}/outputs/phase1_generated_descriptions.json)
        echo "Output lines: ${LINES}"
    fi
else
    echo "Status: FAILED (exit code: ${EXIT_CODE})"
fi

echo "Completion time: $(date)"
echo "======== Job Finished ========"

exit ${EXIT_CODE}
