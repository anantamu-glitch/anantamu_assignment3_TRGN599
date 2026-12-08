#!/bin/bash
# Fig. 2B reproduction: one GPU. Submit from the repo folder:
#   sbatch run_repro.slurm                     (10% subset)
#   FRACTION=1.0 sbatch run_repro.slurm        (all targets)
#SBATCH --job-name=esmfold_fig2b
#SBATCH --account=sli68423_1965
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1        # one GPU; hf_v1 runs on any type. If the queue is long use gpu:p100:1 with CHUNK=64.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -eo pipefail   # no -u: conda activate/deactivate scripts use unset variables
FRACTION="${FRACTION:-0.1}"
BACKEND="${BACKEND:-hf_v1}"              # hf_v1 (Plan B, current) or esm_v0 (Plan A)
ENV="${ENV:-/scratch1/$USER/envs/esmfold_hf}"
CHUNK="${CHUNK:-}"                       # set CHUNK=64 if running on a 16 GB p100

module purge
module load conda/25.11.0
eval "$(conda shell.bash hook)"
conda activate "$ENV"
export TORCH_HOME="/scratch1/$USER/torch_cache"   # weights (~10 GB) stay out of /home1 and /project2
export HF_HOME="/scratch1/$USER/hf_cache"
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
"$ENV/bin/python" reproduce_fig2b.py --backend "$BACKEND" --fraction "$FRACTION" --seed 0 ${CHUNK:+--chunk-size $CHUNK}
