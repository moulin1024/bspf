#!/bin/bash
#SBATCH -J uniform-large
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=100G
#SBATCH -t 01:30:00
#SBATCH -o uniform-large-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
driver="$root/uniform_poisson/integrate_uniform.py"
fits=(compact local)
fit=${fits[SLURM_ARRAY_TASK_ID%2]}
if ((SLURM_ARRAY_TASK_ID < 2)); then
 BSPF_UNIFORM_SLAB_CHECK=1 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" 65 "$fit" 4
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" 129 "$fit" 8
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" 257 "$fit" 4
else
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$driver" 257 "$fit" 8
fi
