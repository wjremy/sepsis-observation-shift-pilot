#!/bin/bash
#SBATCH --account=dl_jobs
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --output=pilot/out/e26s_%j.out
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
PY=${PY:-python}
nvidia-smi --query-gpu=name --format=csv,noheader
$PY pilot/e26_sepsis_imposed.py --device cuda --threads 2 && echo E26S_DONE
