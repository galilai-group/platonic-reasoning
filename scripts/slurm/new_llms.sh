#!/bin/bash
# PRH alignment of recent LLMs (scripts/slurm/align_base.sh, runs/venv-llm): downloads, then one job per size group.
#   setsid nohup scripts/slurm/new_llms.sh > runs/logs/new_llms.log 2>&1 &
cd "$(dirname "$0")/../.."  # the repository root
PY=$PWD/runs/venv-llm/bin/python
SMALL=(qwen3-8b=Qwen/Qwen3-8B-Base qwen3-14b=Qwen/Qwen3-14B-Base qwen3-30b=Qwen/Qwen3-30B-A3B-Base llama3.1-8b=meta-llama/Llama-3.1-8B
       olmo3-7b=allenai/Olmo-3-1025-7B olmo3-32b=allenai/Olmo-3-1125-32B gpt-oss-20b=openai/gpt-oss-20b phi4-14b=microsoft/phi-4
       glm4.7-flash-31b=zai-org/GLM-4.7-Flash qwen3.5-0.8b=Qwen/Qwen3.5-0.8B-Base
       qwen3.8-27b=Qwen/Qwen3.8-27B qwen3.5-27b=Qwen/Qwen3.5-27B qwen3.5-9b=Qwen/Qwen3.5-9B-Base gemma4-31b=google/gemma-4-31B
       gemma4-12b=google/gemma-4-12B ministral3-14b=mistralai/Ministral-3-14B-Base-2512)
BIG=(llama3.1-70b=meta-llama/Llama-3.1-70B gpt-oss-120b=openai/gpt-oss-120b deepseek-v4-flash-291b=deepseek-ai/DeepSeek-V4-Flash
     mistral-small4-119b=mistralai/Mistral-Small-4-119B-2603)
dl() {  # weights, configs and tokenizers only
  OMP_NUM_THREADS=4 nice $PY -c "
import sys
from huggingface_hub import snapshot_download
for r in sys.argv[1:]:
    print(snapshot_download(r, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.py', '*.jinja', '*.tiktoken'],
                            ignore_patterns=['original/*', 'metal/*', 'consolidated*'], max_workers=8), flush=True)" "${@#*=}"
}
sub() {  # <tag> <sbatch options...> -- <name=id...>
  local tag=$1; shift; local opts=(); while [ "$1" != -- ]; do opts+=("$1"); shift; done; shift
  echo "$(date +%H:%M) align-$tag $(sbatch --parsable -J views-align-$tag $SLURM_LOW "${opts[@]}" --export=ALL,PY=$PY scripts/slurm/align_base.sh "$@"): $*"
}
dl "${SMALL[@]}" && sub new --time=12:00:00 -- "${SMALL[@]}"
dl "${BIG[@]}" && sub new-big --gres=gpu:4 --cpus-per-task=32 --mem=768G --time=12:00:00 -- "${BIG[@]}"
