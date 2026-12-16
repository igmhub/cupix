#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
PY=/opt/homebrew/Caskroom/miniconda/base/envs/cupix/bin/python
cd /Users/k2589466/Software/cupix
CFG=example_configs/thetamin2_iz
INF=$CFG/inference_24c.yaml
LOG=/Users/k2589466/Data/cupix_mcmc/thetamin2_iz_queue.log
mkdir -p /Users/k2589466/Data/cupix_mcmc
echo "queue start $(date)" | tee "$LOG"
run_one() {
  local tag="$1" setup="$2"
  echo "START $(date) $tag" | tee -a "$LOG"
  "$PY" -u scripts/mcmc_sampler.py "$tag" "$setup" "$INF"
  local status=$?
  echo "END $(date) $tag exit=$status" | tee -a "$LOG"
}
for iz in 0 1 2 3; do
  run_one "specs5_igm_iz${iz}_24c_thetamin2_nomax_5par" "$CFG/setup_forecast_iz${iz}.yaml"
done
for iz in 0 1 2 3; do
  run_one "specs5_desi_igm_iz${iz}_24c_thetamin2_nomax_5par" "$CFG/setup_desi_iz${iz}.yaml"
done
echo "queue done $(date)" | tee -a "$LOG"
