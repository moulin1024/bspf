#!/bin/bash
#SBATCH -A euhpc_e07_069
#SBATCH -p boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH -t 00:30:00
#SBATCH -o pressure-sweep-%j.log
set -eo pipefail
root=bench/turbulence_3d
source "$root/leonardo/env.sh"
module load python/3.11.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_PATH="$CUDA_HOME"
case "${PRESSURE_MMS:-0}" in
  0) kind=vortex ;;
  1) kind=mixed_mms ;;
  wave|gaussian) kind=${PRESSURE_MMS}_mms ;;
  *) exit 2 ;;
esac
out="$PWD/$root/evidence/${kind}_sweep_$SLURM_JOB_ID"
mkdir -p "$out"
nvidia-smi > "$out/gpu.txt"
export BSPF_NEKRS_OCCA_CACHE="${BSPF_NEKRS_OCCA_CACHE:-$out/occa}" BSPF_NEKRS_CASE_CACHE="$out/cache"
if [[ "$1" == calibrate ]]; then exec "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/vortex_pressure/mixed.py"; fi
if [[ "$1" == all ]]; then
    for method in nekRS MFEM BSPF Chebyshev FC-Gram; do
        "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/vortex_pressure/sweep.py" "$method" "$out" "${@:2}"
    done
else
    "$BSPF_TOOLCHAIN_ROOT/python/bin/python" "$root/vortex_pressure/sweep.py" "$1" "$out" "${@:2}"
fi
