#!/bin/bash
set -eu
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset TAIL_EXPERIMENT PYTHONPATH
run_service(){
  local framework=$1 label=$2 port=$3
  if [[ $label == $framework ]]; then
    PYTHONPATH="$PWD/pilot" TAIL_EXPERIMENT=single-tenant-qwen3 TAIL_MODE=on bash real-$framework.sh 8B >pilot/$label.log 2>&1 &
  else
    bash real-$framework.sh 8B >pilot/$label.log 2>&1 &
  fi
  p=$!
  echo "$label $p"
  until curl -sf http://127.0.0.1:$port/v1/models >/dev/null; do kill -0 $p || return 1; sleep 2; done
  if [[ $label == $framework ]]; then
    python pilot/loadtest.py $port pairs >pilot/${label}pairs.jsonl 2>pilot/$label.err
  fi
  python pilot/loadtest.py $port hot >pilot/${label}hot.jsonl 2>>pilot/$label.err
  kill -TERM $p
  wait $p || true
  sleep 4
}
for name in "$@"; do
 case $name in
 v*) run_service v "$name" 18001 ;;
 s*) run_service s "$name" 18002 ;;
 esac
done
