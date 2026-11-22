#!/bin/bash
#SBATCH -J order8-fit
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH -t 00:30:00
#SBATCH -o order8-fit-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$root/uniform_poisson"
fits=("16 12 1e-12 1e-6" "16 12 0 0" "16 12 1e-12 0" "16 12 0.1 1e-6" "12 12 1e-12 1e-6" "12 10 1e-12 1e-6" "10 10 1e-12 1e-6" "8 8 1e-12 1e-6" "12 12 0.1 1e-6" "16 12 10 1e-6" "10 9 1e-12 1e-6" "16 12 1e-12 0.01")
for ((i=SLURM_ARRAY_TASK_ID;i<${#fits[@]};i+=2)); do
 read -ra fit <<< "${fits[i]}"
 path=$(IFS=-; echo "${fit[*]}")
 for n in 65 129 177 257; do
   if [[ -s "$d/results/refined8-$path/$n-gaussian-qplus4.json" ]]; then continue; fi
   "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/pilot.py" "$n" refined8 --extra 4 --fit "${fit[@]}"
 done
done
