#!/bin/bash
#SBATCH -J order8-check
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o order8-check-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$root/uniform_poisson"
fits=("8 8" "10 9" "12 10" "12 12" "16 12")
read -ra fit <<< "${fits[SLURM_ARRAY_TASK_ID]}"
args=(--fit "${fit[@]}" 1e-12 0 --end-subspans 4)
if ((SLURM_ARRAY_TASK_ID==4)); then args=(--fit 16 12 1e-12 1e-6); fi
for n in 257 177 129 65; do
 opts=()
 if ((n==257)); then opts=(--fine-audit); fi
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/pilot.py" "$n" refined8 --extra 4 "${args[@]}" "${opts[@]}"
done
