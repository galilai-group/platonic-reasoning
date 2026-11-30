"""Reference curve: a VLM (by default Qwen2.5-VL-7B-Instruct on COCO) LoRA-fine-tuned on our k pairs.

    python -m scripts.vlm_finetune <k> <epochs> [--domain D] [--limit N] [--save-steps S]   # repository root, venv-peft python,
                                                                                   # java on PATH (METEOR), 1 GPU
    # and LD_LIBRARY_PATH=$CUDA_LIBS: (the main env's site-packages/nvidia/cu13/lib), else torch 2.11+cu130's
    # nvrtc cannot find its builtins (Qwen2.5-VL's image_grid_thw.prod(-1) on the GPU is JIT-compiled)

Adapters are saved after each epoch; the epoch chosen on validation is tested, and finished stages are skipped. The
tuned configurations (``--tag``, ``--lr``, ``--vision``, ``--eval-every``, ``--draw``, ``--pairs-table``) are compared
by scripts/vlm_select.py.
"""

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root
sys.path.append("runs/pylib")  # pycocoevalcap, after the env's own packages
from scripts.vlm_baselines import DATA, MODELS, RUNS, corpus_of, is_audio, load, prompt, scores  # noqa: E402

HF, OUT = MODELS["qwen2.5-vl-7b"][0], Path("runs/vlm_ft")
VLMS = {"qwen2.5-vl-7b": HF, "qwen3.8-27b": "Qwen/Qwen3.8-27B", "gemma-4-31b": "google/gemma-4-31B-it",
        "gemma-4-12b": "google/gemma-4-12B-it",
        "qwen3-omni-30b": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}  # Gemma 4, Qwen3-Omni: runs/venv-llm
END = "<|im_end|>"  # main() sets Gemma's
KIND = "image"  # "audio" for the sound domains (main() sets it)
NEST = False  # Gemma 4: one list of images per text (main() sets it)
BIG = False  # 27B: gradient checkpointing, batch 4 x 4 (main() sets it)
DOMAIN = {"coco-karpathy": "coco-train", "remote_sensing": "remote_sensing-train", "cxr": "cxr-train",
          "physics-img": "physics-img-train", "physics-imglast": "physics-imglast-train",
          "audiocaps": "audiocaps-train"}  # benchmark -> its training pairs
#: the signal domains with <d>-train pairs
DOMAIN |= {f.parent.name: f"{f.parent.name}-train" for f in sorted(DATA.glob("*/prompt.txt")) if (DATA / f"{f.parent.name}-train/val.parquet").exists()}
DOMAIN["vqa"] = "coco-train"  # out of the box only
DOMAIN |= {f.parent.name: f"{f.parent.name}-train" for f in sorted(DATA.glob("*-oqa/test.parquet"))}  # open-ended (scripts/openqa.py)
TEXT = prompt("coco-karpathy", False)  # main() sets it for --domain
LM = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"  # not the vision tower's MLP
#: Qwen3-Omni's thinker is a mixture of experts: attention projections only
OMNI = r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
#: Qwen3.5 linear-attention layers name their projections in_proj_* and out_proj
LM_HYBRID = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
#: ``--vision`` targets: the input encoder and its projector
VISION = {"qwen3.8-27b": r".*visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12])",
          "gemma-4-31b": r".*(vision_tower\.encoder\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.linear|embed_vision\.embedding_projection)",
          # sound domains: the audio encoder and projector (Gemma-4-12B: only the projection)
          "qwen3-omni-30b": r"^audio_tower\.(layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc[12])|proj[12])$",
          "gemma-4-12b": r".*embed_audio\.embedding_projection"}  # fmt: skip
THINK_OFF = True  # main() unsets it for Qwen3-Omni out of the box
#: the pair set a rendered benchmark's training table follows row for row (its selected pairs: --draw d >= 100)
PAIRS = {"physics-img-train": "physics-train", "physics-imglast-train": "physics-train", "eeg-img-train": "eeg-train",
         "wearable-img-train": "wearable-train"}


def pair_rows(k, src="coco-train", draw=0, table=None):
    """The k pair rows of ``fit:<src>:<k>[:<draw>]``, or the first k rows of ``table``."""
    if table is not None:
        assert draw == 0, "--pairs-table holds one draw's pairs: no --draw"
        df = pd.read_parquet(table).iloc[:k]
        assert len(df) == k, f"{table}: {len(df)} rows for k = {k}"
        return df
    df = pd.read_parquet(DATA / src / "val.parquet").sample(frac=1, random_state=0)
    if draw >= 100:  # the pairs chosen from the anchor (scripts/select_pairs.py)
        ref = PAIRS.get(src, src)
        pos = json.loads((DATA / ref / f"select-k{k}-d{draw}.json").read_text())
        t = pd.read_parquet(DATA / ref / "val.parquet").sample(frac=1, random_state=0) if ref != src else df
        same = len(t) == len(df) and all(list(t.captions.iloc[p]) == list(df.captions.iloc[p]) for p in pos)
        assert same, "VLM inputs not aligned with the pairs"
        return df.iloc[pos]
    return df.iloc[:k] if draw == 0 else df.iloc[torch.randperm(len(df), generator=torch.Generator().manual_seed(draw))[:k].numpy()]


def pairs(k, src="coco-train", draw=0, table=None):
    """Training examples of the k pairs, one per caption (or per question)."""
    df = pair_rows(k, src, draw, table)
    if "prompts" in df:  # question answering: each answer with its own question
        return [{"path": p, "caption": " ".join(str(c).split()), "prompt": q} for p, cs, qs in zip(df.path, df.captions, df.prompts)
                for c, q in zip(cs, qs) if str(c).strip()]  # fmt: skip
    return [{"path": p, "caption": " ".join(str(c).split())} for p, cs in zip(df.path, df.captions) for c in cs if str(c).strip()]


def chat(proc, item=True, text=None):
    """The user turn: the input and the instruction (``text``, else the domain's)."""
    msgs = [{"role": "user", "content": ([{"type": KIND}] if item else []) + [{"type": "text", "text": text or TEXT}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **({"enable_thinking": False} if THINK_OFF else {}))


def encode(proc, texts, paths):
    """The processor on texts and their images (or clips), without a second BOS."""
    bos = proc.tokenizer.bos_token
    kw = {"add_special_tokens": False} if bos and texts[0].startswith(bos) else {}
    if KIND == "audio":
        kw |= {"audio": [load(p, True) for p in paths], "sampling_rate": 16_000}
    else:
        kw["images"] = [[load(p, False)] if NEST else load(p, False) for p in paths]
    return proc(text=texts, padding=True, return_tensors="pt", **kw)


def collate(proc, rows):
    """Left-padded prompt + caption + <|im_end|>; labels on the caption and <|im_end|> only."""
    b = encode(proc, [chat(proc, True, r.get("prompt")) + r["caption"] + END for r in rows], [r["path"] for r in rows])
    b["labels"] = torch.full_like(b["input_ids"], -100)
    for i, r in enumerate(rows):
        t = proc.tokenizer(r["caption"] + END, add_special_tokens=False, return_tensors="pt").input_ids[0]
        assert torch.equal(b["input_ids"][i, -len(t) :], t), r
        b["labels"][i, -len(t) :] = t
    return b


def train(model, proc, k, epochs, out, save_steps, src="coco-train", lr=1e-4, keep=None, draw=0, data=None):
    """LoRA training on the k pairs (or ``data``); saves the adapters of the epochs in ``keep`` (default all)."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    if (out / f"e{epochs}").exists():  # trained
        return

    def save(model, epoch):  # renamed into place once complete
        d, tmp = out / f"e{epoch}", out / "tmp"
        if not d.exists():
            shutil.rmtree(tmp, ignore_errors=True)
            model.save_pretrained(tmp)
            tmp.rename(d)

    class Epochs(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kw):
            if keep is None or round(state.epoch) in keep:
                save(model, round(state.epoch))

    args = TrainingArguments(
        out, per_device_train_batch_size=4 if BIG else 8, gradient_accumulation_steps=4 if BIG else 2,
        gradient_checkpointing=BIG, gradient_checkpointing_kwargs={"use_reentrant": False} if BIG else None, num_train_epochs=epochs, learning_rate=lr,
        lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0, bf16=True, logging_steps=10, seed=0,
        save_strategy="steps", save_steps=save_steps, save_total_limit=1, report_to="none", remove_unused_columns=False,
        label_names=["labels"], dataloader_num_workers=8,
    )  # fmt: skip
    done = sorted(out.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))  # complete
    data = data or pairs(k, src, draw)
    print(f"k={k}: {len(data)} examples, {epochs} epochs, lr {lr:g}, resume from {done[-1].parent if done else None}", flush=True)
    t = Trainer(model=model, args=args, train_dataset=data, data_collator=lambda rows: collate(proc, rows), callbacks=[Epochs()])
    t.train(resume_from_checkpoint=str(done[-1].parent) if done else None)
    del t
    save(model, epochs)  # a requeue resumed from the final checkpoint skips the last on_epoch_end
    for c in out.glob("checkpoint-*"):  # keep only the epoch adapters
        shutil.rmtree(c)
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate(model, proc, adapter, paths, bs=32, max_new=40, prompts=None):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    if adapter is not None:  # None: out of the box (k = 0)
        assert not set_peft_model_state_dict(model, load_file(adapter / "adapter_model.safetensors")).unexpected_keys
    model.eval()
    # Qwen3-Omni's thinker has no eos in its generation config
    eos = model.generation_config.eos_token_id or proc.tokenizer.convert_tokens_to_ids(END)
    preds = []
    for i in range(0, len(paths), bs):
        p = paths[i : i + bs]
        b = encode(proc, [chat(proc, True, t) for t in (prompts[i : i + bs] if prompts else [None] * len(p))], p).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):  # as in training
            y = model.generate(**b, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None,
                               top_k=None, eos_token_id=eos)  # fmt: skip
        preds += [s.strip() for s in proc.tokenizer.batch_decode(y[:, b["input_ids"].shape[1] :], skip_special_tokens=True)]
    return preds


def evaluate(model, proc, adapter, df, bench, name, txt, domain="coco-karpathy", label="ft"):
    """Generations and scores of one adapter on rows ``df``; the vlm.txt lines go to ``txt`` (if any)."""
    max_new = (512 if adapter is None else 200 if domain.startswith("cxr")
               else 80 if domain.startswith("physics-img") or (DATA / domain / "prompt.txt").exists() else 40)  # fmt: skip
    if domain.endswith("-oqa"):  # open-ended: judged later; token F1 only chooses epochs
        preds = generate(model, proc, adapter, list(df.path), max_new=160, prompts=list(df.prompt))
        f1 = [token_f1(p, g[0]) for p, g in zip(preds, df.captions)]
        line = f"{bench} model={name} prompt={label} n={len(df)}: token_f1 {sum(f1) / len(f1):.4f}"
        print(line, flush=True)
        if txt:
            with open(txt, "a") as f:
                f.write(line + "\n")
        return {"scores": {"token_f1": sum(f1) / len(f1)}, "generations": [{"path": p, "pred": c, "refs": list(g), "uid": str(i)}
                                                                          for p, c, g, i in zip(df.path, preds, df.captions, df.uid)]}  # fmt: skip
    if domain == "vqa":  # VQA accuracy (scripts/vqa.py)
        from scripts.vqa import accuracy

        preds = generate(model, proc, adapter, list(df.path), max_new=10, prompts=list(df.prompt))
        ok = [accuracy(p, list(g)) for p, g in zip(preds, df.captions)]
        line = f"{bench} model={name} prompt={label} n={len(df)}: exact {sum(ok) / len(ok):.4f}"
        print(line, flush=True)
        if txt:
            with open(txt, "a") as f:
                f.write(line + "\n")
        ids = df.uid if "uid" in df else df.question_id.astype(str)  # a question id may repeat across splits
        return {"scores": {"exact": sum(ok) / len(ok)}, "generations": [{"path": p, "pred": c, "refs": list(g), "uid": str(i)}
                                                                        for p, c, g, i in zip(df.path, preds, df.captions, ids)]}  # fmt: skip
    preds = generate(model, proc, adapter, list(df.path), max_new=max_new)
    refs = [list(c) for c in df.captions]
    r = scores(domain, preds, refs)
    groups = [("", list(range(len(df))))] + ([(f"/{d}", list(g)) for d, g in df.reset_index(drop=True).groupby("dataset").groups.items()] if "dataset" in df else [])
    for sub, ix in groups:
        rr = r if not sub else scores(domain, [preds[i] for i in ix], [refs[i] for i in ix])
        line = f"{bench}{sub} model={name} prompt={label} n={len(ix)}: " + " ".join(f"{k} {v:.4f}" for k, v in rr.items())
        print(line, flush=True)
        if txt:
            with open(txt, "a") as f:
                f.write(line + "\n")
    return {"scores": r, "generations": [{"path": p, "pred": c, "refs": rs} for p, c, rs in zip(df.path, preds, refs)]}


def token_f1(pred, ref):
    """SQuAD-style token F1 between an answer and a reference."""
    import collections
    import re as _re

    p, r = (_re.findall(r"[a-z0-9]+", str(x).lower()) for x in (pred, ref))
    common = sum((collections.Counter(p) & collections.Counter(r)).values())
    return 0.0 if not common else 2 * common / (len(p) + len(r))


def select(domain, r):
    """The validation score epochs are chosen by: the domain's reported metric, else CIDEr (also for X-rays)."""
    from platonic import reports

    g = r["generations"]
    if domain.endswith("-oqa"):
        return r["scores"]["token_f1"]
    if domain == "vqa":
        return r["scores"]["exact"]
    if domain.startswith("physics-img"):
        return reports.physics_scores(g, "val")["score"]
    if (DATA / domain / "prompt.txt").exists():  # signal domain: its PRIMARY score
        m = importlib.import_module(f"platonic.modalities.{corpus_of(domain)}")
        s = m.score(g)
        return s[getattr(m, "PRIMARY", next(iter(s)))]
    return r["scores"]["CIDEr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("epochs", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--save-steps", type=int, default=250)
    ap.add_argument("--domain", default="coco-karpathy", choices=list(DOMAIN))
    ap.add_argument("--model", default="qwen2.5-vl-7b", choices=list(VLMS), help="k = 0: out of the box, no training")
    ap.add_argument("--reselect", action="store_true", help="re-choose the epoch by select() (adapters and validation "
                    "generations kept) and test it; earlier choices' test files move to <domain>/superseded/")
    ap.add_argument("--epoch", type=int, help="test this epoch (chosen elsewhere on validation, e.g. CheXbert F1)")
    ap.add_argument("--hint", action="store_true", help="k = 0 only: the prompt shows 3 texts of the domain's corpus as "
                    "style examples (vlm_baselines.prompt hint: no pair, the texts our method also reads)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vision", action="store_true", help="LoRA also on the input encoder (vision tower, or audio encoder for the omni models) and projector (VISION)")
    ap.add_argument("--eval-every", type=int, default=1, help="adapters saved and validated every n epochs (and the last)")
    ap.add_argument("--tag", default="", help="a configuration's name: its own folders and output names")
    ap.add_argument("--no-test", action="store_true", help="validation only (scripts/vlm_select.py chooses and tests)")
    ap.add_argument("--draw", type=int, default=0, help="the k pairs of platonic/domain.py's fit:<src>:<k>:<draw>")
    ap.add_argument("--pairs-table", help="the first k rows of this parquet, in order (one draw of our pairs: the matched "
                    "commands of scripts/{openqa,dynqa}.py), instead of the domain's shuffled pairs")
    a = ap.parse_args()
    global TEXT, HF, BIG, END, NEST, KIND, THINK_OFF
    THINK_OFF = not (a.model.startswith("qwen3-omni") and a.k == 0)
    TEXT, src, pre = prompt(a.domain, a.hint and a.k == 0), DOMAIN[a.domain], "" if a.domain == "coco-karpathy" else f"{a.domain}-"
    HF, BIG = VLMS[a.model], a.model in ("qwen3.8-27b", "gemma-4-31b", "qwen3-omni-30b")
    END, NEST = ("<turn|>", True) if a.model.startswith("gemma") else (END, False)
    KIND = "audio" if is_audio(a.domain) else "image"
    assert KIND == "image" or a.model in ("gemma-4-12b", "qwen3-omni-30b"), "this VLM does not hear audio"
    pre = pre if a.model == "qwen2.5-vl-7b" else f"{a.model}-{pre}"  # the 7B's folders keep their names
    out, cap = OUT / (f"smoke-{pre}k{a.k}" if a.limit else f"{pre}k{a.k}"), RUNS / a.domain
    out = out.with_name(f"{out.name}-{a.tag}") if a.tag else out
    cap.mkdir(parents=True, exist_ok=True)
    name = lambda e: f"{a.model}-{a.tag or 'ft'}-k{a.k}-e{e}"  # noqa: E731
    evals = [e for e in range(1, a.epochs + 1) if e % a.eval_every == 0 or e == a.epochs]
    if a.no_test and not a.limit and all((out / f"val-e{e}.json").exists() for e in evals):
        return print(f"{out}: every validation done, skipped")
    txt = lambda f: None if a.limit else cap / f  # noqa: E731  (smoke tests append no lines)
    zs = "hint" if a.hint else "zs"
    if a.k == 0 and not a.limit and (cap / f"vlm-{a.model}-{zs}.json").exists():
        return print(f"{a.model} out of the box on {a.domain} done, skipped")
    if not a.limit and not (a.reselect or a.epoch) and (old := list(cap.glob(f"vlm-{name('*')}-ft.json"))):
        return print(f"k={a.k} done ({old[0]}), skipped")
    if a.pairs_table:  # never reuse adapters trained on other pairs
        rec = out / "pairs-table.txt"
        assert (rec.exists() and rec.read_text() == a.pairs_table) or not any(out.glob("*")), f"{out} holds a run on other pairs: another --tag"
        out.mkdir(parents=True, exist_ok=True)
        rec.write_text(a.pairs_table)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    proc = AutoProcessor.from_pretrained(HF)
    proc.tokenizer.padding_side = "left"
    if a.model == "qwen3-omni-30b":  # the thinker (text out); the speech talker is dropped
        from transformers import Qwen3OmniMoeForConditionalGeneration

        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(HF, dtype=torch.bfloat16, attn_implementation="sdpa")
        full.disable_talker()
        model = full.thinker.cuda()
        del full
    else:
        model = AutoModelForImageTextToText.from_pretrained(HF, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if a.k == 0:  # out of the box: test rows only
        test = pd.read_parquet(DATA / a.domain / "test.parquet")[: a.limit]
        r = evaluate(model, proc, None, test, a.domain, a.model, txt("vlm.txt"), a.domain, zs)
        f = out.with_name(out.name + "-test-smoke.json") if a.limit else cap / f"vlm-{a.model}-{zs}.json"
        return f.write_text(json.dumps(r["generations"], indent=1, ensure_ascii=False))
    if BIG:
        model.enable_input_require_grads()  # gradient checkpointing with frozen embeddings
    lm = LM if a.model == "qwen2.5-vl-7b" else OMNI if a.model == "qwen3-omni-30b" else LM_HYBRID
    lm = f"(?:{lm})|(?:{VISION[a.model]})" if a.vision else lm
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lm, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    out.mkdir(parents=True, exist_ok=True)
    if not all((out / f"val-e{e}.json").exists() or (out / f"e{e}").is_dir() for e in evals):  # else trained, validation stopped
        train(model, proc, a.k, a.epochs, out, a.save_steps, src, a.lr, set(evals), a.draw,
              pairs(a.k, table=a.pairs_table) if a.pairs_table else None)

    val, cider = pd.read_parquet(DATA / a.domain / "val.parquet")[: a.limit], {}
    for e in evals:
        f = out / f"val-e{e}.json"
        if not f.exists():
            if not (out / f"e{e}").exists():  # a requeue may skip this epoch's callback
                print(f"k={a.k}: no adapter for epoch {e}, not evaluated", flush=True)
                continue
            r = evaluate(model, proc, out / f"e{e}", val, f"{a.domain}-val", name(e), txt("vlm-ft-val.txt"), a.domain)
            f.write_text(json.dumps(r, indent=1, ensure_ascii=False))
        cider[e] = select(a.domain, json.loads(f.read_text()))
        if not a.limit and not a.domain.startswith("cxr"):  # keep only the best and last adapters
            top = max(cider, key=lambda x: (cider[x], -x))  # X-ray epochs are chosen by CheXbert
            for x in cider:
                if x not in (top, a.epochs, a.epoch) and (out / f"e{x}").is_dir():
                    shutil.rmtree(out / f"e{x}")
    best = a.epoch or max(cider, key=lambda e: (cider[e], -e))
    print(f"k={a.k} val {'CIDEr' if not a.domain.startswith('physics-img') else 'metric'} by epoch {cider}: epoch {best}", flush=True)
    if a.no_test:
        return
    if a.reselect or a.epoch:  # earlier choices of this k move aside
        for f in cap.glob(f"vlm-{name('*')}-ft.json"):
            if f.name != f"vlm-{name(best)}-ft.json":
                (cap / "superseded").mkdir(exist_ok=True)
                f.rename(cap / "superseded" / f.name)
        if (cap / f"vlm-{name(best)}-ft.json").exists():
            return print(f"k={a.k}: epoch {best} already tested")
    test = pd.read_parquet(DATA / a.domain / "test.parquet")[: a.limit]
    r = evaluate(model, proc, out / f"e{best}", test, a.domain, name(best), txt("vlm.txt"), a.domain)
    f = out / "test-smoke.json" if a.limit else cap / f"vlm-{name(best)}-ft.json"
    f.write_text(json.dumps(r["generations"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
