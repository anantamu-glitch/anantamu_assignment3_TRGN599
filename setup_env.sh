#!/bin/bash
# Build the ESMFold environment on USC CARC.
# Run this INSIDE an interactive GPU session (see README step 2), not on the login node.
#
# Plan A = authors' code (fair-esm + OpenFold) -> lets you run esmfold_v0, the paper's model.
# Plan B = Hugging Face port (transformers)     -> no compiling, but only esmfold_v1.
# Usage:  bash setup_env.sh A     or     bash setup_env.sh B
set -eo pipefail   # no -u: conda activate/deactivate scripts use unset variables
PLAN="${1:-A}"

# ---- EDIT THESE ------------------------------------------------------------
ENV_ROOT="/scratch1/$USER/envs"        # VERIFY: your CARC scratch path; envs are large
# ---------------------------------------------------------------------------

module purge
module load conda/25.11.0
eval "$(conda shell.bash hook)"
mkdir -p "$ENV_ROOT"

if [ "$PLAN" = "A" ]; then
  ENV="$ENV_ROOT/esmfold_v0"
  # Authors pin Python 3.7 / PyTorch 1.12 / CUDA 11.3; README allows Python <=3.9.
  conda create -y -p "$ENV" python=3.9
  conda activate "$ENV"
  conda install -y -c pytorch -c nvidia pytorch=1.12.1 cudatoolkit=11.3
  # OpenFold compiles CUDA kernels and needs an nvcc that matches PyTorch's CUDA (11.3).
  # CARC only has CUDA 12.x modules, so install a matching nvcc + an older gcc into the env.
  # UNVERIFIED: these channel/package names are my best guess -- if either fails, go to Plan B.
  conda install -y -c "nvidia/label/cuda-11.3.1" cuda-nvcc cuda-cudart-dev
  conda install -y -c conda-forge "gxx_linux-64=9"
  export CUDA_HOME="$ENV"
  export CC="$ENV/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$ENV/bin/x86_64-conda-linux-gnu-g++"
  # CUDA 11.3 supports V100 (7.0), A100 (8.0), A40 (8.6). It does NOT support L40S/H100.
  export TORCH_CUDA_ARCH_LIST="6.0;7.0;8.0;8.6"

  pip install "fair-esm[esmfold]" biopython biotite pandas
  pip install 'dllogger @ git+https://github.com/NVIDIA/dllogger.git'
  pip install 'openfold @ git+https://github.com/aqlaboratory/openfold.git@4b41059694619831a7db195b7e0988fc4ff3a307'

  python -c "import esm, openfold, torch; print('OK', torch.__version__, torch.cuda.is_available()); esm.pretrained.esmfold_v0"
else
  ENV="$ENV_ROOT/esmfold_hf"
  conda create -y -p "$ENV" python=3.10
  conda activate "$ENV"
  # Pinned: torch 2.5.1/cu121 still supports older GPUs (P100/V100); transformers 4.46.3 has
  # EsmForProteinFolding.infer_pdb and EsmFoldingTrunk.set_chunk_size.
  pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  pip install "transformers==4.46.3" "numpy<2" biopython biotite pandas
  python -c "from transformers import EsmForProteinFolding; import torch; print('OK', torch.__version__, torch.cuda.is_available())"
fi
echo "Environment ready at $ENV"
