#!/bin/bash
#PBS -N lhs_video
#PBS -l select=1:ncpus=4:mem=16gb
#PBS -l walltime=02:00:00
#PBS -o /gpfs/home/jd925/Adding_stellar_masses/Simulation_emulator/FULL_EMULATOR/explainer_video/job_output.log
#PBS -e /gpfs/home/jd925/Adding_stellar_masses/Simulation_emulator/FULL_EMULATOR/explainer_video/job_error.log

WORKDIR=/gpfs/home/jd925/Adding_stellar_masses/Simulation_emulator/FULL_EMULATOR/explainer_video
source /gpfs/home/jd925/miniforge3/etc/profile.d/conda.sh
conda activate keir_env
cd $WORKDIR
export MPLBACKEND=Agg
python -u $WORKDIR/make_lhs_video.py $ARGS
