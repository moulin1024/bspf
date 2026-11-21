#!/bin/bash
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 00:15:00
#SBATCH -o pressure-audit-%j.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/vortex_pressure/audit.py" "$@"
