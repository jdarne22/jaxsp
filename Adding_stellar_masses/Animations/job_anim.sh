#!/bin/bash
#PBS -N anim
#PBS -l select=1:ncpus=8:mem=256gb
#PBS -l walltime=24:00:00
#PBS -o /gpfs/home/jd925/Adding_stellar_masses/Animations/logs/job_anim_output.log
#PBS -e /gpfs/home/jd925/Adding_stellar_masses/Animations/logs/job_anim_error.log

# Usage: qsub -v MODE=all job_anim.sh      (MODE = compute | render | all, default all)
# The run to animate is set in RUN at the top of Master_animation.py.

WORKDIR=/gpfs/home/jd925/Adding_stellar_masses/Animations
MODE=${MODE:-all}

source /gpfs/home/jd925/miniforge3/etc/profile.d/conda.sh
conda activate keir_env

cd $WORKDIR

mkdir -p logs
mkdir -p /gpfs/home/jd925/jax_cache

export JAX_COMPILATION_CACHE_DIR=/gpfs/home/jd925/jax_cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"

python -u $WORKDIR/Master_animation.py $MODE 2>&1 | tee $WORKDIR/logs/live_anim_2_output.log
