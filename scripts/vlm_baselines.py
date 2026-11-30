"""Zero-shot vision-language (and audio-language) captioning baselines on the domain test sets.

    python -m scripts.vlm_baselines <domain> <model> [--hint] [--limit N]     # runs/vlm_venv python, java on PATH (METEOR)

``--hint`` adds 3 random corpus texts as style examples; ``--limit N`` is a smoke test. Score lines are appended to
``runs/domains/<domain>/vlm.txt`` and generations written to ``vlm-<model>-<prompt>.json`` (an existing file is skipped).
"""

import argparse
import json
import sys
import types
from pathlib import Path

import pandas as pd

import platonic  # $PRH_PROOF, or prh-proof next to this repository

PRH = platonic.PRH_PROOF / "prh"
sys.modules.setdefault("prh", types.ModuleType("prh")).__path__ = [str(PRH)]  # prh.metrics without prh/__init__
from prh.metrics import _norm, caption_scores  # noqa: E402

DATA, RUNS = Path("data/domains"), Path("runs/domains")
QWEN = {"max_pixels": 1280 * 28 * 28}
MODELS = {
    "qwen2.5-vl-7b": ("Qwen/Qwen2.5-VL-7B-Instruct", QWEN),
    "qwen2.5-vl-32b": ("Qwen/Qwen2.5-VL-32B-Instruct", QWEN),
    "internvl3-8b": ("OpenGVLab/InternVL3-8B-hf", None),
    "llava-ov-7b": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", None),
    "qwen2-audio-7b": ("Qwen/Qwen2-Audio-7B-Instruct", None),
}
AUDIO = ("audiocaps",)


def corpus_of(domain):
    """The unpaired text corpus of a benchmark (``<d>-img`` reads that of ``<d>``)."""
    if domain.startswith("physics-img"):
        return "physics"
    return domain[:-4] if domain.endswith("-img") and (DATA / domain[:-4] / "text.parquet").exists() else domain


def is_audio(domain):
    """Sound benchmarks: AudioCaps and the signal domains of audio files."""
    return domain in AUDIO or (((DATA / domain / "prompt.txt").exists() or domain.endswith("-oqa")) and str(
        pd.read_parquet(DATA / domain / "val.parquet", columns=["path"]).path.iloc[0]).endswith((".wav", ".flac")))


def prompt(domain, hint):
    """The domain's instruction, and with ``hint`` 3 random texts of its corpus as style examples."""
    if domain == "remote_sensing":
        p = "Describe this aerial image in one sentence."
    elif domain.startswith("cxr"):
        p = "You are a radiologist. Write the findings section of the report for this chest X-ray."
    elif domain == "vqa" or domain.endswith("-oqa"):  # every row carries its own question
        p = ""
    elif domain.startswith("physics-img"):
        when = "at one time step" if domain == "physics-imglast" else "at 4 consecutive time steps (columns)"
        p = (f"This image shows the fields of a 2D physics simulation (rows labelled by field name), {when}. Describe the simulation in one or two sentences: the physical system and the values of its parameters.")
    elif domain == "coco-karpathy":
        p = "Describe this image in one sentence."
    elif domain in AUDIO:
        p = "Describe this sound in one sentence."
    elif (DATA / domain / "prompt.txt").exists():  # the signal domains
        p = (DATA / domain / "prompt.txt").read_text().strip()
    if hint:
        ex = pd.read_parquet(DATA / corpus_of(domain) / "text.parquet", columns=["text"]).text.sample(3, random_state=0)
        what = "sound" if is_audio(domain) else "image"
        p += f"\nMatch the style of these example texts, which are not about this {what}:\n" + "\n".join(
            "- " + " ".join(t.split()[:60]) for t in ex
        )
    return p


def load(path, audio):
    """An image as RGB, or a WAV file as a mono float waveform at 16 kHz (as ``domain._wave``)."""
    if not audio:
        from PIL import Image

        return Image.open(path).convert("RGB")
    import torch
    import torchaudio
    from scipy.io import wavfile

    r, w = wavfile.read(path)
    w = torch.as_tensor(w, dtype=torch.float32) / (32768.0 if w.dtype.kind == "i" else 1.0)
    return torchaudio.functional.resample(w.mean(1) if w.dim() == 2 else w, r, 16_000).numpy()


def generate(domain, model, text, paths, chunk=512):
    """Greedy generations of ``model`` for ``text`` on each image or clip of ``paths``."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    hf, kw = MODELS[model]
    kind = "audio" if domain in AUDIO else "image"
    msgs = [{"role": "user", "content": [{"type": kind, kind: "x"}, {"type": "text", "text": text}]}]
    chat = AutoProcessor.from_pretrained(hf).apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    print(chat, flush=True)
    n = 8192 if kind == "audio" else 16384  # Qwen2-Audio's context is 8192
    llm = LLM(hf, max_model_len=n, limit_mm_per_prompt={kind: 1}, mm_processor_kwargs=kw, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=200 if domain.startswith("cxr") else 100)
    preds = []
    for i in range(0, len(paths), chunk):
        batch = [{"prompt": chat, "multi_modal_data": {kind: load(p, kind == "audio")}} for p in paths[i : i + chunk]]
        preds += [o.outputs[0].text.strip() for o in llm.generate(batch, sp, use_tqdm=False)]
        print(f"{len(preds)}/{len(paths)}", flush=True)
    return preds


def scores(domain, preds, refs):
    """``caption_scores``, and BLEU-1..3 for chest X-rays (same normalisation)."""
    r = caption_scores(preds, refs, more=True)
    if domain.startswith("cxr"):
        from pycocoevalcap.bleu.bleu import Bleu

        res = {i: [_norm(p)] for i, p in enumerate(preds)}
        b = Bleu(4).compute_score({i: [_norm(x) for x in rs] for i, rs in enumerate(refs)}, res, verbose=0)[0]
        r = {f"BLEU-{k + 1}": b[k] for k in range(3)} | r
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain")
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--hint", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    test = pd.read_parquet(DATA / a.domain / "test.parquet")[: a.limit].reset_index(drop=True)
    name = "hint" if a.hint else "zs"
    tag = f"vlm-{a.model}-{name}" + ("-smoke" if a.limit else "")
    if not a.limit and (RUNS / a.domain / f"{tag}.json").exists():  # a requeued job resumes
        return print(f"{a.domain} {tag} done, skipped")
    preds = generate(a.domain, a.model, prompt(a.domain, a.hint), list(test.path))
    refs = [list(c) for c in test.captions]
    (RUNS / a.domain).mkdir(parents=True, exist_ok=True)
    subsets = [("", test.index)] + ([(f"/{k}", g.index) for k, g in test.groupby("dataset")] if "dataset" in test else [])
    for sub, idx in subsets:
        r = scores(a.domain, [preds[i] for i in idx], [refs[i] for i in idx])
        line = f"{a.domain}{sub} model={a.model} prompt={name} n={len(idx)}: " + " ".join(f"{k} {v:.4f}" for k, v in r.items())
        print(line, flush=True)
        if not a.limit:
            with open(RUNS / a.domain / "vlm.txt", "a") as f:
                f.write(line + "\n")
    out = [{"path": p, "pred": c, "refs": r} for p, c, r in zip(test.path, preds, refs)]
    (RUNS / a.domain / f"{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
