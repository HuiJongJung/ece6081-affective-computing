#!/bin/bash
# M2 재실행: 사전학습 crop을 Baseline/Stress/Amusement 단일 조건 구간으로 제한 (configs 그대로, --set 없음). GPU 0만 사용.
source /home/oem/jhj/affective-computing/env.sh; cd $A/ece6081-affective-computing
export CUDA_VISIBLE_DEVICES=0
R="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7 $PY"
L=$A/logs/rerun_conditions; mkdir -p $L
echo "=== commit $(git log --oneline -1)"
STEPS=("make_windows|scripts/make_windows.py" "m2|scripts/run_common.py --model m2" "tables|scripts/make_tables.py" "rq2|scripts/run_rq2.py" "rq3|scripts/run_rq3.py" "m2_seed43|scripts/run_common.py --model m2 --seed 43" "rq4|scripts/run_rq4.py")
for s in "${STEPS[@]}"; do
  n=${s%%|*}; c=${s#*|}
  t0=$(date +%s); echo "=== $n 시작 $(date +%H:%M:%S) : $c"
  $R $c > $L/$n.log 2>&1; rc=$?
  echo "--- $n 끝 $(date +%H:%M:%S) rc=$rc 걸린 시간 $(($(date +%s)-t0))s"
  [ $rc -eq 0 ] || { echo "=== RERUN_FAIL $n"; tail -20 $L/$n.log; exit 1; }
  [ $n = make_windows ] && { echo "window diff vs committed:"; git diff --stat -- results/windows; }
done
echo "=== RERUN_DONE $(date +%H:%M:%S)"
