#!/bin/bash
#SBATCH -J pressure-five
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH --array=8-39
#SBATCH -o pressure-five-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
methods=(MFEM BSPF FC-Gram Chebyshev)
method=${methods[SLURM_ARRAY_TASK_ID/8-1]}
d="$root/uniform_poisson"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/pressure-five-XXXXXXXX")
for ((n=33+8*(SLURM_ARRAY_TASK_ID%8); n<=257; n+=64)); do
 base="$d/results/five_gpu_degree9/$method/$n"
 if [[ -s "$base-wave.json" && -s "$base-gaussian.json" ]] && grep -q setup_inclusive_wall_s "$base-wave.json" && grep -q setup_inclusive_wall_s "$base-gaussian.json"; then continue; fi
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/five_gpu.py" "$method" "$n" "$scratch"
done
