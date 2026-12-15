#!/bin/bash
#SBATCH --account=dl_jobs
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --output=pilot/out/e30_%j.out
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
PY=${PY:-python}
nvidia-smi --query-gpu=name --format=csv,noheader
$PY pilot/e30_firstlayer.py --threads 4 && echo E30_DONE
