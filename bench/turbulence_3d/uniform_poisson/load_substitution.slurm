#!/bin/bash
#SBATCH -J bspf-load-diag
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 00:15:00
#SBATCH --array=0
#SBATCH -o bspf-load-diag-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 CUPY_TF32=1
"$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/load_substitution.py" 177
