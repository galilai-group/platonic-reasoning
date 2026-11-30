#!/bin/bash
# Sourced by the reasoning launchers: gpt-oss-120b answers, gpt-oss-120b and Qwen3.8-27B judge.
#   answer [--full] <max tokens> <prompts.json>...   # prompts-<kind>-k<k>.json -> answers-<kind>@gptoss-k<k>.json
#   judge <judging chats.json>...                    # <chats>@gptoss.json, <chats>@qwen38.json
NG=${SLURM_GPUS_ON_NODE:-1}
V=runs/venv-vllm/bin/python P=runs/venv-peft/bin/python

_deal() {  # _deal <first GPU> <GPUs> "<command>" <item>...: one process per GPU
  local g0=$1 n=$2 cmd=$3 g i
  shift 3
  for ((g = 0; g < n; g++)); do
    local mine=()
    for ((i = g; i < $#; i += n)); do mine+=("${@:i+1:1}"); done
    [ ${#mine[@]} -gt 0 ] && (export CUDA_VISIBLE_DEVICES=$((g0 + g)); $cmd "${mine[@]}") &
  done
}

answer() {
  local full= n f pairs=()
  [ "$1" = --full ] && { full=--full; shift; }
  n=$1
  shift
  for f in "$@"; do pairs+=("$f=$(echo "$f" | sed -E 's/prompts-([a-z0-9]+)-(k[0-9]+(d[0-9]+)?)\.json$/answers-\1@gptoss-\2.json/')"); done
  _deal 0 "$NG" "$V scripts/llm_answer.py --pairs --model openai/gpt-oss-120b $full --max-tokens $n" "${pairs[@]}"
  wait
}

judge() {
  local f jo=() jq=() h=$((NG > 1 ? NG / 2 : 1))
  for f in "$@"; do
    case $f in *@gptoss.json|*@qwen38.json) continue ;; esac
    [ -e "$f" ] || continue
    [ -f "${f%.json}@gptoss.json" ] || jo+=("$f=${f%.json}@gptoss.json")
    [ -f "${f%.json}@qwen38.json" ] || jq+=("$f=${f%.json}@qwen38.json")
  done
  echo "judging: ${#jo[@]} files for gpt-oss, ${#jq[@]} for Qwen3.8"
  _deal 0 $h "$V scripts/llm_answer.py --pairs --model openai/gpt-oss-120b --max-tokens 512" "${jo[@]}"
  [ "$NG" = 1 ] && wait
  _deal $((NG > 1 ? h : 0)) $h "$P scripts/llm_answer_hf.py --max-tokens 6" "${jq[@]}"
  wait
}
