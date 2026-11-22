#!/bin/bash
#SBATCH -J bspf-acoustic-march
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -o acoustic-march-%j.log
# Each line of the case file (first argument) holds the arguments of one acoustic_march.py run;
# with an array job, task i runs line i+1, otherwise every line runs in sequence.
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 CUPY_TF32=0
py="$BSPF_TOOLCHAIN_ROOT/python/bin/python"
nvidia-smi --query-gpu=name --format=csv,noheader
if [[ -n "$SLURM_ARRAY_TASK_ID" ]]; then
  line=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$1")
  $py "$root/uniform_poisson/acoustic_march.py" $line
else
  while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    $py "$root/uniform_poisson/acoustic_march.py" $line
  done < "$1"
fi
