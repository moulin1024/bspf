#!/bin/bash
#SBATCH -J fc6-pressure
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH -t 00:30:00
#SBATCH -o fc6-pressure-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$root/uniform_poisson"
for ((n=17+8*SLURM_ARRAY_TASK_ID; n<=257; n+=16)); do
  for field in wave gaussian; do
    if [[ ! -s "$d/results/fc6/$n-$field.json" ]]; then
      "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/fc6.py" "$n" "$field"
    fi
  done
done
