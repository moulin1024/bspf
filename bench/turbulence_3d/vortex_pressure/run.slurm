#!/bin/bash
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH -o vortex-pressure-%j.log
set -eo pipefail
source bench/turbulence_3d/leonardo/env.sh
module load python/3.11.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_PATH="$CUDA_HOME"
"$BSPF_TOOLCHAIN_ROOT/python/bin/python" bench/turbulence_3d/vortex_pressure/generate.py
