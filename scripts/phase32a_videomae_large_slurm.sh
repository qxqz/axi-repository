#!/usr/bin/bash

#SBATCH -J phase32a-vmae-L
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 1-0
#SBATCH -o logs/%A-phase32a-vmae-large.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

source /data/$USER/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609
LOCAL_ROOT=/local_datasets/$USER/202609
DATASET_ROOT=/data/cyclamen/repos/blackbox-analysis/data/095.교통사고_영상_데이터/01.데이터

mkdir -p "${LOCAL_ROOT}/data"
mkdir -p "${LOCAL_ROOT}/output"
mkdir -p "${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/outputs"

export HF_HOME="${LOCAL_ROOT}/hf_cache"
export TRANSFORMERS_CACHE="${LOCAL_ROOT}/hf_cache"

cd "${REPO_ROOT}/working_dir"

python -u src/phase17_train.py \
    --exp_name phase32a \
    --backbone videomae-large

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "Backing up results..."
    if [ -d "${LOCAL_ROOT}/output" ]; then
        cp -r "${LOCAL_ROOT}/output/"* "${REPO_ROOT}/outputs/" 2>/dev/null
        echo "Backup completed"
    fi
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi

echo "======== Job Finished ========"
