#!/bin/bash
# 기준 모델(M0)로 RQ1 ~ RQ4. M2 결과(results/)를 덮지 않도록 results/baseline_m0/에 쓴다. CPU만 사용.
set -e
source /home/oem/jhj/affective-computing/env.sh
export CUDA_VISIBLE_DEVICES=
cd /home/oem/jhj/affective-computing/ece6081-affective-computing
R=results/baseline_m0
mkdir -p $R/predictions
cp results/predictions/m0_seed42.csv $R/predictions/
RUN="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7 $PY"
step(){ n=$1; shift; t0=$(date +%s); echo "=== $n 시작 $(date +%T)"; "$@"; echo "--- $n 끝 $(date +%T) 걸린 시간 $(( $(date +%s)-t0 ))s"; }
step tables_rq1 $RUN scripts/make_tables.py --results-dir $R --set rq1.model=m0
step rq2 $RUN scripts/run_rq2.py --model m0 --results-dir $R
step rq3 $RUN scripts/run_rq3.py --model m0 --results-dir $R
step m0_seed43_bs $RUN scripts/run_common.py --model m0 --seed 43 --bootstrap --results-dir $R
step rq4 $RUN scripts/run_rq4.py --model m0 --results-dir $R --set rq4.bootstrap=true
echo M0_RQ_DONE
