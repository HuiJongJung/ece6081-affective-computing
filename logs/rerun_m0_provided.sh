#!/bin/bash
# M0를 과제 제공 기준 특징(신호별 통계 7개)으로 바꿔 다시 실행. 공통 실험 + M0 RQ1~RQ4. CPU만 사용, --set 없음 (rq4 bootstrap만 M0용).
set -e
source /home/oem/jhj/affective-computing/env.sh; export CUDA_VISIBLE_DEVICES=
cd $A/ece6081-affective-computing
RUN="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7 $PY"
step(){ n=$1; shift; t0=$(date +%s); echo "=== $n 시작 $(date +%T)"; "$@"; echo "--- $n 끝 $(date +%T) 걸린 시간 $(( $(date +%s)-t0 ))s"; }
echo "=== commit $(git log --oneline -1)"
step m0 $RUN scripts/run_common.py --model m0
step tables $RUN scripts/make_tables.py
R=results/baseline_m0
cp results/predictions/m0_seed42.csv $R/predictions/
step tables_rq1 $RUN scripts/make_tables.py --results-dir $R --set rq1.model=m0
step rq2 $RUN scripts/run_rq2.py --model m0 --results-dir $R
step rq3 $RUN scripts/run_rq3.py --model m0 --results-dir $R
step m0_seed43_bs $RUN scripts/run_common.py --model m0 --seed 43 --bootstrap --results-dir $R
step rq4 $RUN scripts/run_rq4.py --model m0 --results-dir $R --set rq4.bootstrap=true
echo "=== M0_PROVIDED_DONE"
