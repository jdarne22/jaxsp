#!/bin/bash
#PBS -N Precomp_SegII_NFW_cNFW
#PBS -l select=1:ncpus=1:mem=512gb:ngpus=1:gpu_type=A100
#PBS -l walltime=24:00:00
#PBS -J 0-5
#PBS -o /gpfs/home/jd925/Adding_stellar_masses/logs/job_precomp_NFW_cNFW_output_^array_index^.log
#PBS -e /gpfs/home/jd925/Adding_stellar_masses/logs/job_precomp_NFW_cNFW_error_^array_index^.log

set -o pipefail

WORKDIR=/gpfs/home/jd925/Adding_stellar_masses

source /gpfs/home/jd925/miniforge3/etc/profile.d/conda.sh
conda activate keir_env

cd $WORKDIR

mkdir -p logs
mkdir -p /gpfs/home/jd925/jax_cache

export JAX_COMPILATION_CACHE_DIR=/gpfs/home/jd925/.jax_cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export TF_GPU_ALLOCATOR=cuda_malloc_async







python -u $WORKDIR/Generating_m22_functions_SegII_NFW_to_cNFW.py 2>&1 | tee $WORKDIR/logs/live_precomp_SegII_NFW_cNFW_output_${PBS_ARRAY_INDEX}.log
