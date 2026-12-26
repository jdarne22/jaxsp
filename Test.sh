#!/bin/bash
#SBATCH --job-name=jax_slurm_check
#SBATCH --partition=rogers_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=slurm-jax-check-%j.out
#SBATCH --error=slurm-jax-check-%j.err

set -euo pipefail

source /users/k2589466/miniconda3/etc/profile.d/conda.sh
conda activate jax-gpu

python - <<‘PY’
import os
import jax
import jax.numpy as jnp

print(“JAX version:“, jax.__version__)
print(“CUDA_VISIBLE_DEVICES:“, os.environ.get(“CUDA_VISIBLE_DEVICES”))
print(“JAX default backend:“, jax.default_backend())
print(“JAX devices:“, jax.devices())
print(“GPU devices:“, jax.devices(“gpu”))

if not jax.devices(“gpu”):
    raise RuntimeError(“No GPU visible to JAX on rogers_gpu”)

x = jnp.ones((4, 4), dtype=jnp.float32)
y = x @ x
z = jax.jit(lambda a: a + 1.0)(y)

print(“Matrix result:“)
print(z)
print(“SUCCESS: JAX sees the GPU and ran a small computation.”)
PY