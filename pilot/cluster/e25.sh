#!/bin/bash
#SBATCH --account=dl_jobs
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --output=pilot/out/e25_%j.out
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root
PY=${PY:-python}
nvidia-smi --query-gpu=name --format=csv,noheader
$PY pilot/e25_sepsis_fixes.py --check && $PY pilot/e25_sepsis_fixes.py --device cuda --threads 2 --part 1 && echo E25_PART1_DONE && $PY pilot/e25_sepsis_fixes.py --device cuda --threads 2 --part 2 && echo E25_DONE
