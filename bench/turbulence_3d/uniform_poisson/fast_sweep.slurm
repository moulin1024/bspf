#!/bin/bash
#SBATCH -J pressure-fast-sweep
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 00:15:00
#SBATCH --array=0-7
#SBATCH -o pressure-fast-sweep-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 CUPY_TF32=1
for ((n=33+8*SLURM_ARRAY_TASK_ID;n<=257;n+=64)); do
  "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/paired_fast.py" "$n" "$@"
done
