#!/bin/bash
#SBATCH -J uniform-integral
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50G
#SBATCH -t 00:30:00
#SBATCH -o uniform-integral-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
fits=(compact local)
for n in 65 129 257; do
 for factor in 0 2 3 4 8; do
  if ((factor*(n-1)>800)); then continue; fi
  "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/integrate_uniform.py" "$n" "${fits[SLURM_ARRAY_TASK_ID]}" "$factor"
 done
done
