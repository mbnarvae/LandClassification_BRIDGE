#!/usr/bin/env bash
# EXP007b (run 2) — remaining steps after the raw downloads, in order. Logs: data/processed/exp007b/run_<step>.log
# Each step skips work already on disk, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
C=experiments/exp007b_modis_c6_faithful/experiment.yaml
L=data/processed/exp007b
run() { echo "$(date '+%F %T') start $*" >> $L/run_all.log
        uv run python scripts/exp007_modis_c6.py "$@" --config $C > "$L/run_${1}${3:+_$3}.log" 2>&1
        echo "$(date '+%F %T') done  $*" >> $L/run_all.log; }
# wait for the raw downloads started separately
while pgrep -f "exp007_modis_c6.py (zone_nbar|training_nbar|training_vcf|features)" > /dev/null; do sleep 120; done
run zone_nbar                 # completes any tile left behind
run features
run training_vcf
run priors
run vcf_prior
run train
run predict
run official --years 2001,2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020
run hmm --run noprior
run hmm --run priors
run train_rows
echo "$(date '+%F %T') all done" >> $L/run_all.log
