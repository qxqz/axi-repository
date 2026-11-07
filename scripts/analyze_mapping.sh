#!/usr/bin/bash

#SBATCH -J mapping-analysis
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=16G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u3
#SBATCH -t 0-1
#SBATCH -o logs/%A-mapping-analysis.out

echo "======== Job Started ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

source /data/$USER/anaconda3/bin/activate
conda activate axi

REPO_ROOT=/data/cyclamen/repos/202609/working_dir

cd "${REPO_ROOT}"

python -u src/analyze_mapping_gaps.py

echo "======== Job Finished ========"
