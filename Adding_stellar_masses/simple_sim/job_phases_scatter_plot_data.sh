#!/bin/bash
#PBS -N phase_scatter_data
#PBS -l select=1:ncpus=4:mem=100gb
#PBS -l walltime=04:00:00
#PBS -o /gpfs/home/jd925/Adding_stellar_masses/simple_sim/logs/job_phase_scatter_data_output.log
#PBS -e /gpfs/home/jd925/Adding_stellar_masses/simple_sim/logs/job_phase_scatter_data_error.log

# Report a Python failure as a job failure, despite the pipe into tee
set -o pipefail

WORKDIR=/gpfs/home/jd925/Adding_stellar_masses/simple_sim

source /gpfs/home/jd925/miniforge3/etc/profile.d/conda.sh
conda activate keir_env

cd $WORKDIR

mkdir -p logs
mkdir -p /gpfs/home/jd925/jax_cache

export JAX_COMPILATION_CACHE_DIR=/gpfs/home/jd925/jax_cache
# No GPU needed: this only reads checkpoints and takes medians
export JAX_PLATFORMS=cpu

python -u $WORKDIR/Plotting/Phases_scatter_plot_data.py 2>&1 | tee $WORKDIR/logs/live_phase_scatter_data_output.log
