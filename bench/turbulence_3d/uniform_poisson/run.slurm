#!/bin/bash
#SBATCH -J uniform-poisson
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o uniform-poisson-%A_%a.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export CUDA_PATH="$CUDA_HOME" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
presets=(default jets6 refined jets8 refined8)
preset=${presets[SLURM_ARRAY_TASK_ID]}
complete() {
 local base="$root/uniform_poisson/results/$preset/$1"
 [[ -s "$base-cardinality.json" || ( -s "$base-wave-qplus$2.json" && -s "$base-gaussian-qplus$2.json" ) ]]
}
for n in 17 33 65 129 161 177 257; do
 if complete "$n" 0; then continue; fi
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/pilot.py" "$n" "$preset"
done
for n in 65 257; do
 if complete "$n" 4; then continue; fi
 "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/uniform_poisson/pilot.py" "$n" "$preset" --extra 4
done
