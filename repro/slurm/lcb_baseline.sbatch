#!/bin/bash -l
# LCB-medium candidate generation + heuristic baselines on FarmShare.
# Sets up the cluster env, then runs repro/run/lcb_pipeline.sh.
#
# Full (32B, 2 GPUs, 207 problems):
#   sbatch --gres=gpu:2 --time=02:00:00 --export=ALL,MODEL=Qwen/Qwen2.5-Coder-32B-Instruct,KEY=qwen25_32b,N=207,TP=2,OUT=repro/experiments/YYYY-MM-DD_lcb_medium_32b repro/slurm/lcb_baseline.sbatch
# Smoke (7B, 1 GPU, 5 problems):
#   sbatch --gres=gpu:1 --time=00:45:00 --export=ALL,MODEL=Qwen/Qwen2.5-Coder-7B-Instruct,KEY=qwen25_7b,N=5,TP=1,OUT=repro/experiments/YYYY-MM-DD_cluster_smoke repro/slurm/lcb_baseline.sbatch
#SBATCH --job-name=lcb-baseline
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=/scratch/users/iriscai/failure-recovery/logs/%x-%j.out

cd /scratch/users/iriscai/failure-recovery
source /scratch/users/iriscai/venvs/failure-recovery/bin/activate
export HF_HOME=/scratch/users/iriscai/hf HF_HUB_OFFLINE=1
export PORT=$((8000 + SLURM_JOB_ID % 1000))
echo "job $SLURM_JOB_ID"
bash repro/run/lcb_pipeline.sh
