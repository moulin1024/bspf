#!/bin/bash
#SBATCH -J poisson-window12
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o uniform-window12-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$root/uniform_poisson"
for ((n=17+8*SLURM_ARRAY_TASK_ID; n<=257; n+=16)); do
  base="$d/results/refined12pt/$n"
  if [[ -s "$base-wave-qplus4.json" && -s "$base-gaussian-qplus4.json" ]]; then continue; fi
  "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/pilot.py" "$n" refined12pt --extra 4
done
