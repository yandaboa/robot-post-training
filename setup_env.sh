#!/bin/bash
# Setup script for openpi + LIBERO conda environment
# Creates 'openpi_libero' conda env with Python 3.11
set -e

ENV_NAME="openpi_libero"
OPENPI_DIR="/gscratch/weirdlab/yanda/vlas/openpi"
LIBERO_DIR="/gscratch/weirdlab/yanda/vlas/LIBERO"
SITE_PACKAGES="/mmfs1/gscratch/weirdlab/yanda/miniforge3/envs/${ENV_NAME}/lib/python3.11/site-packages"

echo "=== Creating conda environment: $ENV_NAME (Python 3.11) ==="
conda create -n "$ENV_NAME" python=3.11 -y

echo "=== Installing cmake 3.x via conda (needed for egl_probe) ==="
conda install -n "$ENV_NAME" "cmake<4" -c conda-forge -y

echo "=== Upgrading pip ==="
conda run -n "$ENV_NAME" pip install --upgrade pip

# Install JAX + numpy together to avoid jax pulling in numpy 2.x
# JAX 0.5.3 requires numpy>=1.26; numpy 1.26.4 matches the openpi uv.lock pin
# NOTE: robosuite 1.4.1 later overrides this to 1.26.4 anyway
echo "=== Installing JAX with CUDA 12 + numpy ==="
conda run -n "$ENV_NAME" pip install "jax[cuda12]==0.5.3" "numpy==1.26.4"

# PyTorch 2.7.x ships CUDA wheels on PyPI (unified since 2.7.0)
echo "=== Installing PyTorch 2.7.1 ==="
conda run -n "$ENV_NAME" pip install "torch==2.7.1" "torchvision" "torchaudio"

echo "=== Installing openpi core dependencies ==="
conda run -n "$ENV_NAME" pip install \
    "augmax>=0.3.4" \
    "dm-tree>=0.1.8" \
    "einops>=0.8.0" \
    "equinox>=0.11.8" \
    "flatbuffers>=24.3.25" \
    "flax==0.10.2" \
    "fsspec==2026.2.0" \
    "gcsfs==2026.2.0" \
    "gym-aloha>=0.1.1" \
    "imageio>=2.36.1" \
    "jaxtyping==0.2.36" \
    "ml_collections==1.0.0" \
    "numpydantic>=1.6.6" \
    "opencv-python>=4.10.0.84" \
    "orbax-checkpoint==0.11.13" \
    "sentencepiece>=0.2.0" \
    "tqdm-loggable>=0.2" \
    "tyro>=0.9.5" \
    "wandb>=0.19.1" \
    "beartype==0.19.0" \
    "treescope>=0.1.7" \
    "transformers==4.53.2" \
    "rich>=14.0.0" \
    "polars>=1.30.0" \
    "tensorstore==0.1.74"

echo "=== Installing lerobot from pinned commit ==="
GIT_LFS_SKIP_SMUDGE=1 conda run -n "$ENV_NAME" pip install \
    "git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"

# openpi-client has numpy<2 constraint; install with --no-deps then restore numpy
echo "=== Installing openpi-client ==="
conda run -n "$ENV_NAME" pip install -e "$OPENPI_DIR/packages/openpi-client" --no-deps

echo "=== Installing openpi (editable) ==="
conda run -n "$ENV_NAME" pip install -e "$OPENPI_DIR" --no-deps

echo "=== Installing LIBERO simulation dependencies ==="
# robosuite 1.4.1 required (1.5.x reorganized modules and breaks LIBERO)
# gym 0.26.2 required (LIBERO uses old gym API)
conda run -n "$ENV_NAME" pip install \
    "hydra-core>=1.2.0" \
    "easydict" \
    "robomimic" \
    "robosuite==1.4.1" \
    "bddl" \
    "future" \
    "thop" \
    "gym"

# Fix fsspec version conflict between gcsfs and datasets (from lerobot)
echo "=== Fixing fsspec version ==="
conda run -n "$ENV_NAME" pip install "fsspec==2026.2.0" "gcsfs==2026.2.0"

# Add LIBERO project root to Python path
# This LIBERO repo uses a nested structure: LIBERO/libero/libero/ is the package
# Code imports as 'libero.libero.envs', so LIBERO/ must be in the path
echo "=== Adding LIBERO to Python path ==="
echo "$LIBERO_DIR" > "$SITE_PACKAGES/libero_src.pth"

# Pre-create LIBERO config to avoid interactive prompt on first import
echo "=== Initializing LIBERO config ==="
mkdir -p ~/.libero
cat > ~/.libero/config.yaml << YAML
benchmark_root: $LIBERO_DIR/libero/libero
bddl_files: $LIBERO_DIR/libero/libero/bddl_files
init_states: $LIBERO_DIR/libero/libero/init_files
datasets: $LIBERO_DIR/libero/datasets
assets: $LIBERO_DIR/libero/libero/assets
YAML

echo ""
echo "=== Setup complete! ==="
echo "Activate with: conda activate $ENV_NAME"
echo ""
echo "NOTE: In this LIBERO repo, import as 'import libero.libero' (not 'import libero')"
echo "      e.g.: from libero.libero.envs import ... "
echo ""
echo "=== Sanity check ==="
conda run -n "$ENV_NAME" python -c "
import jax; print('JAX:', jax.__version__, '| GPUs:', jax.devices())
import torch; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
import openpi; print('openpi: OK')
import libero.libero; print('libero.libero: OK')
import libero.libero.envs; print('libero.libero.envs: OK')
import robosuite; print('robosuite:', robosuite.__version__)
import lerobot; print('lerobot: OK')
print('ALL OK')
"
