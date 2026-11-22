#!/bin/bash
#SBATCH -J pressure-packed
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH -t 00:40:00
#SBATCH --array=0-5
#SBATCH -o pressure-packed-%A_%a.log
set -eu
groups=("16 24 32 17" "18 25 33 19" "20 26 34 21" "22 27 35 23" "28 29 36 37" "30 31 38 39")
d=bench/turbulence_3d/uniform_poisson
pids=()
for shard in ${groups[SLURM_ARRAY_TASK_ID]}; do
 srun --exclusive --exact -N1 -n1 -c8 --mem=117G --gpus-per-task=1 \
   env SLURM_ARRAY_TASK_ID="$shard" bash "$d/five_gpu.slurm" &
 pids+=($!)
done
exit_status=0
for pid in "${pids[@]}"; do wait "$pid" || exit_status=1; done
exit "$exit_status"
