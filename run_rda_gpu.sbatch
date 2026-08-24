#!/bin/bash
#SBATCH --job-name=rda_crpi
#SBATCH --partition=med_24h_4gpu   # Matches your 24h requirement
#SBATCH --ntasks=64                # Optimized: Requests 64 cores for fast environment stepping
#SBATCH --gpus=1                   # Explicitly request 1 GPU for CUDA acceleration
#SBATCH --time=24:00:00            # Matches the partition limit
#SBATCH --output=rda_crpi_%j.out

# Load configuration for Conda
source ~/.bashrc
conda activate rl_sim

# Navigate to the RDA repository (update this path if your folder name is different on the server)
cd ~/Reward-Design-Agent

# LOGGING: Verify allocation via SLURM environment variables
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Cores Allocated by SLURM: $SLURM_NTASKS"
echo "GPU Allocated: $CUDA_VISIBLE_DEVICES"

# IMPORTANT: Export your Gemini API keys if you are running the full VLM pipeline
export GEMINI_API_KEYS="your_key_1,your_key_2,your_key_3"

# =====================================================================
# CHOOSE YOUR RUN MODE:
# =====================================================================

# Option A: Run the FULL VLM Pipeline (Reward Design with Gemini)
echo "Starting RDA Pipeline with CRPI on CUDA..."
python main.py --env BipedalWalker-v3 --timesteps 100000 --iterations 15 --target_reward 300.0 --algo crpi

# Option B: Run the raw CRPI Baseline (No VLM, just training to completion)
# echo "Starting CRPI Baseline on CUDA..."
# python train_crpi_baseline.py
