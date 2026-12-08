#!/bin/bash
#SBATCH --job-name=esmfold_cameo
#SBATCH --account=sli68423_1965            # full account name, see README step 1
#SBATCH --partition=gpu                 # VERIFY with: sinfo -s
#SBATCH --gres=gpu:a100:1               # Plan A needs V100/A100/A40 (CUDA 11.3). Try gpu:v100:1 if A100 queue is long.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -eo pipefail   # no -u: conda activate/deactivate scripts use unset variables
MODEL="${MODEL:-v0}"                     # v0 (Plan A) or hf_v1 (Plan B)
ENV="${ENV:-/scratch1/$USER/envs/esmfold_v0}"

module purge
module load conda/25.11.0
eval "$(conda shell.bash hook)"
conda activate "$ENV"
export TORCH_HOME="/scratch1/$USER/torch_cache"    # ~10+ GB of weights; keep out of $HOME
export HF_HOME="/scratch1/$USER/hf_cache"

nvidia-smi
python fold.py --fasta data/targets.fasta --out "preds_${MODEL}" --model "$MODEL" --seed 0
python score_tm.py --preds "preds_${MODEL}" --natives data/native --usalign ./USalign \
                   --out "results_${MODEL}.csv"
