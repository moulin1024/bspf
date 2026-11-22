#!/bin/bash
#SBATCH -J order8-local
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o order8-local-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$root/uniform_poisson"
windows=(16 12)
w=${windows[SLURM_ARRAY_TASK_ID]}
for n in 65 129 177 257 97 145 209 241; do
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$d/pilot.py" "$n" refined8 --extra 4 --fit "$w" 12 1e-12 1e-6 --end-subspans 4
done
