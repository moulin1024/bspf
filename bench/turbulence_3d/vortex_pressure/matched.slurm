#!/bin/bash
#SBATCH -J pressure31
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH --array=0-44
#SBATCH -o pressure31-%A_%a.log
set -eu -o pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_PATH="$CUDA_HOME"
methods=(BSPF Chebyshev FC-Gram MFEM nekRS)
method=${methods[SLURM_ARRAY_TASK_ID/9]}
shard=$((SLURM_ARRAY_TASK_ID%9))
out="${1:?supply a campaign directory}"
mkdir -p "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/pressure31-XXXXXXXX")
export BSPF_NEKRS_OCCA_CACHE="$scratch/occa" BSPF_NEKRS_CASE_CACHE="$scratch/cache"
if [[ "$method" == nekRS && -n "${NEK_WARM_CACHE:-}" ]]; then cp -R "$NEK_WARM_CACHE" "$BSPF_NEKRS_OCCA_CACHE"; fi
grid=()
for ((n=17;n<=257;n+=8)); do grid+=("$n"); done
for ((i=shard;i<31;i+=9)); do
 n=${grid[i]}
 for mode in wave gaussian; do
    target="$out/${mode}_mms/$method/$n"
    if [[ -s "$target/case.json" && -s "$target/pressure.npy" ]]; then continue; fi
    export PRESSURE_MMS="$mode"
    stage="$scratch/$mode"
    dir="$stage/$method/$n"
    if ! "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/vortex_pressure/sweep.py" "$method" "$stage" --nodes "$n"; then
       mkdir -p "$target"
       for log in "$dir"/*.log; do if [[ -f "$log" ]]; then cp "$log" "$target/"; fi; done
       exit 1
    fi
    mkdir -p "$target"
    mv "$dir/pressure.npy" "$target/"
    mv "$dir/case.json" "$target/"
    # Delete only this completed case's node-local scratch intermediates.
    rm -rf -- "$dir"
 done
done
