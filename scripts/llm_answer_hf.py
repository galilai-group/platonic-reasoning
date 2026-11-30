"""Greedy answers of an instruct model to files of chats through transformers, for models vLLM cannot serve.

    runs/venv-peft/bin/python scripts/llm_answer_hf.py [--model Qwen/Qwen3.8-27B] [--max-tokens 48] [--full] <prompts.json>=<answers.json> ...
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="<prompts.json>=<answers.json>")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--full", action="store_true", help="keep every line of the answer (open questions), not the first")
    a = ap.parse_args()
    todo = [p.split("=") for p in a.pairs if not Path(p.split("=")[1]).exists()]
    if not todo:
        return
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    tok.padding_side = "left"
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    for src, dst in todo:
        if Path(dst).exists():  # answered by another job meanwhile
            continue
        chats = json.load(open(src))
        msgs = [[{"role": t["role"], "content": [{"type": "text", "text": t["content"]}]} for t in c] for c in chats]
        texts = [proc.apply_chat_template(c, add_generation_prompt=True, tokenize=False, enable_thinking=False) for c in msgs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        out = [None] * len(texts)
        for i in range(0, len(order), a.batch):
            ix = order[i : i + a.batch]
            x = tok([texts[j] for j in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                g = m.generate(**x, max_new_tokens=a.max_tokens, do_sample=False)
            for j, y in zip(ix, tok.batch_decode(g[:, x["input_ids"].shape[1] :], skip_special_tokens=True)):
                out[j] = y.strip() if a.full else (y.strip().split("\n") or [""])[0]
        json.dump(out, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print(f"{len(chats)} chats answered by {a.model} -> {dst}", flush=True)


if __name__ == "__main__":
    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    main()
