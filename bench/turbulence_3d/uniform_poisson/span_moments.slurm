#!/bin/bash
#SBATCH -J span-moments
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH -t 00:30:00
#SBATCH -o span-moments-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
driver="$root/uniform_poisson/poisson_moments.py"
if ((SLURM_ARRAY_TASK_ID==0)); then
 for n in 33 65 129; do "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" "$n" 24; done
else
 for n in 65 97 177; do "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" "$n" 20; done
fi
