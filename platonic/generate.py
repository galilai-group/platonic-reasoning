"""Text-only view generators: an instruct language model rewrites each text on its own.

    python -m platonic.generate <prompt> <shard> <n_shards> [coco]   # training captions: runs/gen[-coco]/<prompt>/<shard>.pt
    python -m platonic.generate wiki <prompt> <block> [<n> | <domain>]  # Wikipedia sentences or a domain's corpus: runs/wikigen/<name>
    python -m platonic.generate wikicombine <name> <prompt folder> ...  # each text and its samples, hedges removed
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

import platonic  # noqa: F401  (puts prh on the path)

MODEL = os.environ.get("VIEWS_LM", "Qwen/Qwen2.5-7B-Instruct")
#: "hf" or "vllm" (faster, in runs/venv-vllm)
ENGINE = os.environ.get("VIEWS_ENGINE", "hf")
SAMPLES = 4
#: ``<prompt>-b``, ``-c``, ...: more samples of a prompt, other seeds
PROMPTS = {
    "para": "Rewrite the following text with different words and sentence structure. Keep exactly the same meaning, "
    "add no information, and reply with the rewritten text only.\n\nText: {}",
    # another observer of the same scene
    "other": 'One person wrote this caption for a photo:\n\n"{}"\n\nWrite the caption that another person, looking at '
    "the same photo, might write. Use your own words and describe what is visible; you may notice different details, "
    "but do not contradict the caption. Reply with one sentence only.",
    # what is visible, without the writer's style
    "literal": 'Here is a photo caption:\n\n"{}"\n\nRewrite it as a short, plain description of what is visible in the '
    "photo: the main objects or people, what they are doing, and where. Drop opinions, names and style. Reply with "
    "one sentence only.",
    # a new observation imagined from the scene
    "imagine": 'Imagine the photo described by this caption:\n\n"{}"\n\nDescribe that photo in one new sentence, as if '
    "you were seeing it yourself, including concrete visual details (colors, clothing, background) that such a photo "
    "would plausibly show. Reply with the sentence only.",
    "imagine-detail": 'Imagine the photo described by this caption:\n\n"{}"\n\nDescribe that photo in one or two new '
    "sentences, as if you were seeing it yourself: the people, animals and objects, what they look like (colors, "
    "clothing, sizes), what they are doing, and the setting and background. Reply with the description only.",
    "imagine-viewer": 'Imagine a photo that this caption was written for:\n\n"{}"\n\nYou are a different person looking '
    "at that photo. Write your own one-sentence caption of what you see, in your own words, mentioning the visible "
    "details you find most salient. Reply with the caption only.",
    "imagine-scene": 'Read this caption of a photo:\n\n"{}"\n\nImagine the full scene in the photo, then describe it in '
    "one sentence that names the main subject, the action and the setting, adding the visual details such a scene "
    "would typically show. Reply with the sentence only.",
    "imagine-varied": 'Many different photos could have this caption:\n\n"{}"\n\nImagine one of them, not necessarily the '
    "most typical, and describe it in one or two sentences as if you were seeing it: the people, animals and objects, "
    "what they look like (colors, clothing, sizes), what they are doing, and the setting and background. Reply with "
    "the description only.",
    # Wikipedia sentences
    "wiki-imagine": 'Imagine a photograph that could illustrate this sentence from an encyclopedia:\n\n"{}"\n\nDescribe '
    "that photograph in one or two sentences, as if you were looking at it: the main subject, what it looks like "
    "(colors, materials, shapes), what is happening, and the setting or background. Do not hedge. Reply with the "
    "description only.",
    "wiki-caption": "Write the caption of a photograph that could appear next to this sentence in an encyclopedia "
    'article:\n\n"{}"\n\nReply with the caption only.',
    # any domain: <MODALITY> is the first line of data/domains/<domain>/modality.txt
    "pvs-imagine": 'Imagine the <MODALITY> described by this text:\n\n"{}"\n\nYou are another observer perceiving the '
    "same <MODALITY>. Describe it in one or two sentences, in your own words: what is there and how it is arranged. Do "
    "not hedge. Reply with the description only.",
    "pvs-paraphrase": 'Paraphrase this description of a <MODALITY>, keeping its meaning:\n\n"{}"\n\nReply with the '
    "paraphrase only.",
    "pvs-literal": "Rewrite this description of a <MODALITY>, keeping only what the <MODALITY> itself would show and "
    'removing opinions, context and anything it would not show:\n\n"{}"\n\nReply with the rewrite only.',
    "pvs-report": 'This text describes a <MODALITY>:\n\n"{}"\n\nWrite the short, terse report that an automatic '
    "analyzer of the <MODALITY> would print for it. Reply with the report only.",
    "pvs-caption": 'This text describes a <MODALITY>:\n\n"{}"\n\nWrite a short caption of the same <MODALITY>, as a '
    "person would. Reply with the caption only.",
    # questions and answers on a text (scripts/vqa.py)
    "vqa": 'Here is a description of a photo:\n\n"{}"\n\nWrite five questions that someone looking at this photo could '
    "ask, each with its answer. Answers are one to three words in lower case, as in a visual question answering "
    'dataset: "yes" or "no", a number in digits, a color, an object, an activity or a place. Mix the questions: at '
    'least one yes/no question answered "yes", one answered "no" (about something plausible that the photo does not '
    'show), one "how many" question, and questions about what, which color, where or what someone is doing. Ask only '
    'what the description lets you answer. Reply with five lines, each "Q: <question> A: <answer>", and nothing else.',
}


NEW_TOKENS = {"vqa": 160}


def train_captions(corpus="flickr") -> list[str]:
    """Training captions in order: Flickr30k's, COCO's Karpathy train + restval, or a ``file-``/``wiki-`` table."""
    if corpus.startswith("file-"):  # pyarrow only: no pandas in the vLLM env
        import pyarrow.parquet as pq

        return pq.read_table(Path("runs/gen-texts") / f"{corpus[5:]}.parquet")["text"].to_pylist()
    if corpus.startswith("wiki-"):  # scripts/wiki.py sentences <n>
        import pyarrow.parquet as pq

        return pq.read_table(Path("runs/wiki") / f"sentences-{corpus[5:]}.parquet")["text"].to_pylist()
    import pandas as pd
    from prh import data

    if corpus == "coco":
        df = pd.concat([pd.read_parquet(data.COCO / f"coco_{s}.parquet") for s in ("train", "restval")])
        return [c for r in df.sentences for c in r]
    df = pd.read_csv(data.FLICKR / "flickr_annotations_30k.csv")
    return [c for r in df[df.split == "train"].raw for c in json.loads(r)]


def gen_dir(prompt, corpus="flickr"):
    """Folder of a prompt's rewrites of a corpus."""
    return Path("runs/gen" if corpus == "flickr" else f"runs/gen-{corpus}") / prompt


def _hf(lora, samples, max_new_tokens, seed):
    """Sampler of ``samples`` rewrites per chat with HuggingFace generate."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA plans fail to build on some GPUs
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    if lora:  # <prompt>@<adapter> in runs/lora
        from peft import PeftModel

        lm = PeftModel.from_pretrained(lm, Path("runs/lora") / lora).merge_and_unload().eval()

    def sample(chats, seed):
        x = tok.apply_chat_template(chats, add_generation_prompt=True, return_tensors="pt", padding=True, return_dict=True)
        y = lm.generate(**x.to("cuda"), max_new_tokens=max_new_tokens, do_sample=True, temperature=0.9, top_p=0.95,
                        num_return_sequences=samples)  # fmt: skip
        text = tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
        return [text[j * samples : (j + 1) * samples] for j in range(len(chats))]

    return sample


def _vllm(lora, samples, max_new_tokens, seed):
    """The same sampler served by vLLM, seeded once per job (per-request seeds are slow)."""
    from vllm import LLM, SamplingParams

    assert not lora, "LoRA adapters are sampled with VIEWS_ENGINE=hf"
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=1024, max_num_seqs=1024, max_num_batched_tokens=32768, seed=seed,
              tensor_parallel_size=torch.cuda.device_count())  # fmt: skip
    params = SamplingParams(n=samples, temperature=0.9, top_p=0.95, max_tokens=max_new_tokens)
    tok = llm.get_tokenizer()

    def sample(chats, seed):
        start = time.perf_counter()
        ids = tok(tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
        ready = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": x} for x in ids["input_ids"]], params, use_tqdm=False)
        print(f"{len(chats)} prompts in {ready - start:.0f} s, rewritten in {time.perf_counter() - ready:.0f} s", flush=True)
        return [[o.text for o in r.outputs] for r in out]

    return sample


@torch.no_grad()
def rewrite(texts, prompt, samples, seed, batch=256, max_new_tokens=60, parts=None, part=16384, reverse=False):
    """``samples`` rewrites of each text, in length-sorted batches and seeded parts saved to ``parts`` for resuming."""
    prompt, _, lora = prompt.partition("@")
    sample = (_vllm if ENGINE == "vllm" else _hf)(lora, samples, max_new_tokens, seed)
    batch = part if ENGINE == "vllm" else batch  # vLLM schedules a whole part at once
    order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
    for p in sorted(range(0, len(order), part), reverse=reverse):
        chunk, saved = order[p : p + part], parts and Path(parts) / f"{p // part}.pt"
        if saved and saved.exists():
            for i, t in torch.load(saved).items():
                out[i] = t
            continue
        torch.manual_seed(seed * 100_003 + p // part)
        for k in range(0, len(chunk), batch):
            ids = chunk[k : k + batch]
            chats = [[{"role": "user", "content": PROMPTS[prompt].format(texts[i][:400])}] for i in ids]
            for i, t in zip(ids, sample(chats, seed * 100_003 + p + k)):
                out[i] = [s.strip().strip('"') if texts[i] else "" for s in t]
            print(prompt, p + k + len(ids), "/", len(order), flush=True)
        if saved:
            tmp = saved.with_suffix(f".{os.getpid()}.tmp")  # two jobs may share a folder (reverse)
            torch.save({i: out[i] for i in chunk}, tmp)
            tmp.rename(saved)
    return out


def captions(prompt, shard, n_shards, corpus="flickr"):
    shard, n_shards = int(shard), int(n_shards)
    path = gen_dir(prompt, corpus) / f"{shard}.pt"
    if path.exists():
        return
    texts = train_captions(corpus)
    rows = list(range(shard, len(texts), n_shards))
    name, at, lora = prompt.partition("@")
    base, _, extra = name.rpartition("-") if name not in PROMPTS else (name, "", "")
    seed = shard + 1000 * (ord(extra) - ord("a") if extra else 0)
    base += at + lora
    samples = 1 if corpus.startswith("wiki-") else SAMPLES  # Wikipedia is large
    resumable = samples == 1 or corpus.startswith("file-")  # long shards resume after a preemption
    parts = path.parent / f"{shard}.parts" if resumable else None
    if parts:
        parts.mkdir(parents=True, exist_ok=True)
    batch = 384 if samples == 1 else 256
    new = NEW_TOKENS.get(base.partition("@")[0], 60)
    gen = dict(zip(rows, rewrite([texts[i] for i in rows], base, samples, seed, batch=batch, parts=parts, max_new_tokens=new)))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gen, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)


#: sentences per block (one file each)
WIKI_ROWS = 250_000


def _rows(path, start, count):
    """Rows ``start`` to ``start + count`` of a parquet file's ``text``, reading only the row groups that hold them."""
    import pyarrow.parquet as pq

    f, groups, first, at = pq.ParquetFile(path), [], None, 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        if at < start + count and at + n > start:
            groups, first = groups + [g], at if first is None else first
        at += n
    return f.read_row_groups(groups, columns=["text"])["text"].slice(start - first, count).to_pylist()


def wiki(prompt, index, n=10_000_000, out=Path("runs/wikigen")):
    """Rewrite block ``index`` of ``runs/wiki/sentences-<n>.parquet`` (or domain ``n``'s texts) into ``runs/wikigen``.

    ``<prompt>+<size>`` rewrites with Qwen2.5-<size>-Instruct, tensor parallel on all GPUs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    global MODEL
    name, _, size = prompt.partition("+")
    MODEL = f"Qwen/Qwen2.5-{size.upper()}-Instruct" if size else MODEL
    folder = prompt if str(n).isdigit() else f"{n}-{prompt}"
    path = out / folder / "data" / "train_data" / f"train-{int(index):05d}.parquet"
    if path.exists():
        return
    src = Path("runs/wiki") / f"sentences-{n}.parquet" if str(n).isdigit() else Path("data/domains") / n / "text.parquet"
    texts = _rows(src, int(index) * WIKI_ROWS, WIKI_ROWS)
    parts = path.parent / f"{path.stem}-of-{n}.parts"  # keyed by row within this block
    parts.mkdir(parents=True, exist_ok=True)
    base, _, extra = name.rpartition("-") if name not in PROMPTS else (name, "", "")  # "-b": another sample
    seed = int(index) + 1000 * (ord(extra) - ord("a") if extra else 0)
    if "<MODALITY>" in PROMPTS[base]:
        PROMPTS[base] = PROMPTS[base].replace("<MODALITY>", (src.parent / "modality.txt").read_text().splitlines()[0])
    gen = [g[0] for g in rewrite(texts, base, 1, seed, max_new_tokens=NEW_TOKENS.get(base, 80), parts=parts, part=65536)]
    pq.write_table(pa.table({"org_caption": texts, "alt_gen": gen}), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)


def wikicombine(name, *prompts, out=Path("runs/wikigen")):
    """Join several prompts' rewrites into ``runs/wikigen/<name>``, without hedges, CJK drift or short texts."""
    import re

    import pyarrow as pa
    import pyarrow.parquet as pq

    hedge = re.compile(HEDGE.replace("(the|this)", "(the|this|a|an)"), re.I)  # "A photograph shows ..." as well
    cjk = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
    dest = out / name / "data" / "train_data"
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted((out / prompts[0] / "data" / "train_data").glob("*.parquet")):
        if (dest / f.name).exists() or not all((out / p / "data" / "train_data" / f.name).exists() for p in prompts):
            continue  # done, or a prompt has not rewritten this block yet
        cols = {"org_caption": pq.read_table(f)["org_caption"]}
        for i, p in enumerate(prompts):
            gen = [hedge.sub("", t) for t in pq.read_table(out / p / "data" / "train_data" / f.name)["alt_gen"].to_pylist()]
            gen = [cjk.split(t)[0].strip() for t in gen]  # keep the English start of a drift into Chinese
            cols[f"alt_gen{i}"] = pa.array([t[:1].upper() + t[1:] if len(t.split()) >= 5 else "" for t in gen])
        pq.write_table(pa.table(cols), dest / f.name)


#: opening hedge shared by many rewrites
HEDGE = r"^(the|this) (image|photo|picture|photograph) (most )?(likely |probably )?(shows|showcases|depicts|features|displays|contains|captures|presents|portrays|illustrates|is of)\s+"


if __name__ == "__main__":
    commands = {"wiki": wiki, "wikicombine": wikicombine}
    (commands[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] in commands else captions(*sys.argv[1:]))
