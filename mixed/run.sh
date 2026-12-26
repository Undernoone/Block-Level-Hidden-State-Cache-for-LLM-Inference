#!/bin/bash
set -u
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset TAIL_EXPERIMENT PYTHONPATH
for name in vbase vmix sbase smix; do
  f=${name:0:1}
  port=18001
  [[ $f == s ]] && port=18002
  echo "$(date) starting $name"
  if [[ $name == *mix ]]; then
    PYTHONPATH="$PWD/mixed" TAIL_EXPERIMENT=single-tenant-qwen3 TAIL_MODE=on bash real-$f.sh 8B >mixed/$name.log 2>&1 &
  else
    bash real-$f.sh 8B >mixed/$name.log 2>&1 &
  fi
  p=$!
  for i in {1..100}; do
    kill -0 $p || break
    if curl -sf --max-time 2 http://127.0.0.1:$port/v1/models >/dev/null; then
      timeout 360 python mixed/bench.py $port >mixed/$name.jsonl
      echo "$name benchmark status $?"; break
    fi
    sleep 2
  done
  kill -TERM $p 2>/dev/null
  for i in {1..30}; do kill -0 $p 2>/dev/null || break; sleep 1; done
  kill -KILL $p 2>/dev/null
  wait $p || true
  grep -c MIXED_HIT mixed/$name.log
  sleep 5
done
echo "$(date) done"
