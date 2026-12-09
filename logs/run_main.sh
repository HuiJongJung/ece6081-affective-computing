#!/bin/bash
# ECE6081 본 실험 (README "실행" 순서 그대로, 설정 값은 저장소 그대로). 단계별 시작 · 걸린 시간을 남김
source /home/oem/jhj/affective-computing/env.sh; cd $A/ece6081-affective-computing
R="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7 $PY"
L=$A/logs/main; mkdir -p $L
STEPS=("make_windows|scripts/make_windows.py" "m0|scripts/run_common.py --model m0" "m1|scripts/run_common.py --model m1" "m2|scripts/run_common.py --model m2" "tables|scripts/make_tables.py" "rq2|scripts/run_rq2.py" "rq3|scripts/run_rq3.py" "m2_seed43|scripts/run_common.py --model m2 --seed 43" "rq4|scripts/run_rq4.py")
for s in "${STEPS[@]}"; do
  n=${s%%|*}; c=${s#*|}
  [ -f $L/$n.done ] && { echo "[$n] 이미 끝남"; continue; }
  t0=$(date +%s); echo "=== $n 시작 $(date +%H:%M:%S) : $c"
  $R $c > $L/$n.log 2>&1; rc=$?
  echo "--- $n 끝 $(date +%H:%M:%S) rc=$rc 걸린 시간 $(($(date +%s)-t0))s"
  [ $rc -eq 0 ] || { echo "=== MAIN_FAIL $n"; tail -20 $L/$n.log; exit 1; }
  touch $L/$n.done
done
echo "=== MAIN_DONE $(date +%H:%M:%S)"
