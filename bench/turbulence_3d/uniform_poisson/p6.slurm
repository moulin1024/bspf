#!/bin/bash
#SBATCH -J pressure-p6
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 01:30:00
#SBATCH --array=0-24
#SBATCH -o pressure-p6-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_PATH="$CUDA_HOME"
methods=(nekRS MFEM BSPF FC-Gram Chebyshev)
method=${methods[SLURM_ARRAY_TASK_ID/5]}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/matched-p6-XXXXXXXX")
export BSPF_NEKRS_OCCA_CACHE="$scratch/occa" BSPF_NEKRS_CASE_CACHE="$scratch/nekcache"
for ((i=SLURM_ARRAY_TASK_ID%5;i<31;i+=5)); do
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/p6_case.py" "$method" "$i" "$scratch"
done
