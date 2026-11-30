"""Greedy answers of one instruct language model to files of chats, with vLLM (runs/venv-vllm).

gpt-oss keeps only its final channel; other models keep the first line of the answer.

    runs/venv-vllm/bin/python scripts/llm_answer.py <prompts.json> <answers.json> [model] [max_tokens]
    runs/venv-vllm/bin/python scripts/llm_answer.py --pairs <prompts.json>=<answers.json> ... [--model M] [--max-tokens N] [--full]
"""

import json
import os
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


def answer(lm, chats, model, max_tokens, full=False):
    tok = lm.get_tokenizer()
    oss = "gpt-oss" in model
    if oss:
        chats = [[{"role": "system", "content": f"Reasoning: {os.environ.get('GPTOSS_REASONING', 'low')}"}] + c for c in chats]
    kw = {"enable_thinking": False} if "qwen3" in model.lower() else {}
    ids = tok(tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]
    out = lm.generate([{"prompt_token_ids": x} for x in ids], SamplingParams(temperature=0, max_tokens=max_tokens, skip_special_tokens=not oss))
    res = []
    for o in out:
        t = o.outputs[0].text
        if oss:  # empty if cut off in its analysis
            t = t.split("<|channel|>final<|message|>")[1] if "<|channel|>final<|message|>" in t else ""
            t = t.split("<|return|>")[0].split("<|end|>")[0]
        res.append(t.strip() if full else t.strip().split("\n")[0])  # full: every line
    return res


def main(argv):
    if argv and argv[0] == "--pairs":
        args, model, max_tokens, pairs, full = argv[1:], "Qwen/Qwen2.5-7B-Instruct", 48, [], False
        while args:
            a = args.pop(0)
            if a == "--model":
                model = args.pop(0)
            elif a == "--max-tokens":
                max_tokens = int(args.pop(0))
            elif a == "--full":
                full = True
            else:
                pairs.append(a.split("="))
    else:
        src, dst, model, max_tokens = (argv + ["Qwen/Qwen2.5-7B-Instruct", "48"][len(argv) - 2 :])[:4]
        pairs, max_tokens, full = [(src, dst)], int(max_tokens), False
    todo = [(s, d) for s, d in pairs if not Path(d).exists()]
    if not todo:
        return
    lm = LLM(model, dtype="bfloat16" if "gpt-oss" not in model else "auto", max_model_len=4096, seed=0,
             gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", 0.9)))  # lower it if the first decoding step runs out of memory
    for src, dst in todo:
        if Path(dst).exists():  # answered by another job meanwhile
            continue
        chats = json.load(open(src))
        json.dump(answer(lm, chats, model, max_tokens, full), open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print(f"{len(chats)} chats answered by {model} -> {dst}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
