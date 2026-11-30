"""A domain (``data/domains/<domain>/``) scored against its frozen anchor (first word of ``anchor.txt``).

    python -m platonic.domain align <domain> <name>=<text checkpoint or prh-proof text model> ...
    python -m platonic.domain reward <domain> <name>=<text checkpoint> ...      # PVS reward: validation pairs only
    python -m platonic.domain stability <domain> <name>=<text checkpoint> ...   # how often each candidate wins with fewer pairs
    python -m platonic.domain zeropair <domain> <name>=<text checkpoint> [<text domain>] [<n>] [<seed>...]   # pairfree_venv
    python -m platonic.domain caption <domain> <decoder | retrieve=<JEPA checkpoint> | none> <map>[@<tau>[:<memory>]] [<beam>[+<samples>]] [<tag>] [<text domain>] [val]
"""

import functools
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

import platonic  # noqa: F401  (puts prh-proof's prh on the path)
from prh import features, metrics

DATA, RUNS = Path("data/domains"), Path("runs/domains")
MAX_NEW = 64  # the length decoders were trained on
#: modules with their own self-supervised anchor, tried before the audio reader
SIGNALS = ("wearable", "eeg", "bioacoustics", "lungsound")


def pairs(domain):
    """Validation then test rows of a domain, and which are test."""
    d = [pd.read_parquet(DATA / domain / f"{s}.parquet").assign(test=s == "test") for s in ("val", "test")]
    return pd.concat(d, ignore_index=True)


@functools.cache
def _hf_image_net(name):
    from transformers import AutoImageProcessor, AutoModel

    return AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval().to(features.DEVICE)


def _hf_images(name, paths, batch=64):
    """[CLS] embeddings of a ``transformers`` image encoder, from paths or PIL images."""
    from PIL import Image

    proc, net = _hf_image_net(name)
    out = []
    for i in range(0, len(paths), batch):
        ims = [(p if isinstance(p, Image.Image) else Image.open(p)).convert("RGB") for p in paths[i : i + batch]]
        x = proc(ims, return_tensors="pt")["pixel_values"]
        out.append(net(pixel_values=x.to(features.DEVICE)).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out)


def _wave(p, rate=16_000):
    """A WAV file as a mono float waveform at ``rate`` (scipy: ``torchaudio.load`` needs torchcodec)."""
    import torchaudio
    from scipy.io import wavfile

    r, w = wavfile.read(p)
    w = torch.as_tensor(w, dtype=torch.float32) / (32768.0 if w.dtype.kind == "i" else 1.0)
    return torchaudio.functional.resample(w.mean(1) if w.dim() == 2 else w, r, rate)


@torch.no_grad()
def _hf_audio(name, paths, batch=32, rate=16_000):
    """Mean patch token of a ``transformers`` audio encoder (SSAST trains no [CLS] token)."""
    from transformers import AutoFeatureExtractor, AutoModel

    net = AutoModel.from_pretrained(name).eval().to(features.DEVICE)
    try:
        proc = AutoFeatureExtractor.from_pretrained(name)
    except OSError:  # SSAST ships none; the default AST extractor matches its preprocessing
        from transformers import ASTFeatureExtractor as proc

        proc = proc()
    out, skip = [], getattr(net.config, "num_cls_tokens", 2) if "AST" in type(net).__name__ else 0
    for i in range(0, len(paths), batch):
        x = proc([_wave(p, rate).numpy() for p in paths[i : i + batch]], sampling_rate=rate, return_tensors="pt")
        h = net(**{k: v.to(features.DEVICE) for k, v in x.items()}).last_hidden_state
        out.append(h[:, skip:].mean(1).float().cpu())
    return torch.cat(out)


@functools.cache
def _eat_net(name):
    import safetensors.torch
    from huggingface_hub import hf_hub_download
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # its PreTrainedModel wrapper predates transformers 5
    config = get_class_from_dynamic_module("configuration_eat.EATConfig", name).from_pretrained(name)
    net = get_class_from_dynamic_module("eat_model.EAT", name)(config)
    state = safetensors.torch.load_file(hf_hub_download(name, "model.safetensors"))
    net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    return net.eval().to(features.DEVICE)


@torch.no_grad()
def _eat(name, paths, batch=32, frames=1024):
    """[CLS] token of EAT (remote code), with the model card's preprocessing."""
    import torchaudio

    net = _eat_net(name)

    def mel(p):
        w = _wave(p)
        m = torchaudio.compliance.kaldi.fbank((w - w.mean())[None], htk_compat=True, sample_frequency=16000,
                                              use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0,
                                              frame_shift=10)  # fmt: skip
        m = torch.nn.functional.pad(m, (0, 0, 0, max(0, frames - len(m))))[:frames]
        return (m + 4.268) / (4.569 * 2)

    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([mel(p) for p in paths[i : i + batch]])[:, None].to(features.DEVICE)
        out.append(net.extract_features(x)[:, 0].float().cpu())
    return torch.cat(out)


def anchor_name(domain):
    """The domain's anchor encoder, or ``$ANCHOR``."""
    return os.environ.get("ANCHOR") or (DATA / domain / "anchor.txt").read_text().split()[0]


def _embed(name, paths):
    if all(m in features.IMAGE_MODELS for m in name.split(",")):  # prh-proof encoders, several joined by commas
        return features.embed_images(name, paths)
    from platonic.modalities import physics

    if name.split(":")[0] in physics.MODELS:  # simulation windows
        return physics.embed(name, paths)
    for mod in SIGNALS:
        try:
            m = importlib.import_module(f"platonic.modalities.{mod}")
        except ImportError as e:  # a missing dependency must not block the other domains
            if getattr(e, "name", None) != f"platonic.modalities.{mod}":
                print(f"platonic.modalities.{mod} not importable here ({e}): skipped", file=sys.stderr, flush=True)
            continue
        if name.split(":")[0].split("@")[0] in m.MODELS:  # <model>:<layer> or <model>@<layer> (":" not in cache names)
            return m.embed(name, paths)
    if paths[0].endswith((".wav", ".flac")):
        return (_eat if "EAT" in name else _hf_audio)(name, paths)
    if paths[0].endswith((".mp4", ".avi", ".webm")):
        from platonic.modalities import video

        return video.embed(name, paths)
    from platonic.modalities import molecule

    if name in molecule.MODELS:  # paths are SMILES strings
        return molecule.embed(name, paths)
    from platonic.modalities import protein

    if name in protein.MODELS:  # paths are amino-acid sequences
        return protein.embed(name, paths)
    from platonic.modalities import astro

    if name in astro.MODELS:
        return astro.embed(name, paths)
    return _hf_images(name, paths)


def _save(x, path):
    """``torch.save`` through a temporary file and a rename, so concurrent jobs never read a partial file."""
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    torch.save(x, tmp)
    tmp.rename(path)


def anchor(domain):
    """Anchor features of the validation then test rows (cached)."""
    name = anchor_name(domain)
    path = RUNS / domain / f"anchor-{name.replace('/', '_')}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(_embed(name, pairs(domain).path.tolist()), path)
    return torch.load(path)


def pool(domain, n=20_000):
    """Anchor features of up to ``n`` inputs of the unlabeled pool (seed 0, cached)."""
    name = anchor_name(domain)
    path = RUNS / domain / f"pool-{name.replace('/', '_')}-{n}.pt"
    paths = pd.read_parquet(DATA / domain / "images.parquet").path
    if not path.exists():
        _save(_embed(name, paths.sample(min(n, len(paths)), random_state=0).tolist()), path)
    x = torch.load(path)
    assert len(x) == min(n, len(paths)), f"{path}: {len(x)} rows, the pool of images.parquet has {min(n, len(paths))} (stale cache)"
    return x


def corpus(domain, model, n=20_000, texts=False):
    """Text features of up to ``n`` corpus items (seed 0, cached); an item with ``captions`` gets their mean."""
    df = pd.read_parquet(DATA / domain / "text.parquet")
    items = df.captions if "captions" in df else df.text.map(lambda t: [t])
    c = [list(cs) for cs in items.sample(min(n, len(df)), random_state=0)]
    path = RUNS / domain / f"corpus-{hashlib.sha1(str(model).encode()).hexdigest()[:12]}-{n}.pt"
    if path.exists():
        x = torch.load(path)
    else:
        e = features.embed_texts(model, [s for cs in c for s in cs]).float()
        size = torch.tensor([len(cs) for cs in c])
        x = torch.zeros(len(c), e.shape[1]).index_add_(0, torch.repeat_interleave(torch.arange(len(c)), size), e)
        x = x / size[:, None]
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(x, path)
    return (x, [cs[0] for cs in c]) if texts else x


def align(domain, *specs):
    rows, img = pairs(domain), anchor(domain).double()
    test = torch.tensor(rows.test.to_numpy())
    texts = [c[0] for c in rows.captions]
    for spec in specs:
        name, model = spec.split("=", 1)
        r = metrics.alignment(img, features.embed_texts(model, texts).double(), test)
        line = f"{domain} [{anchor_name(domain)}] {name}: mknn {r['mknn']:.3f} R@1 {r['R@1']:.3f} R@5 {r['R@5']:.3f} cos {r['cos']:.3f} noise {metrics.matched_noise(r['cos']):.2f} ({int(test.sum())} test, {int((~test).sum())} val pairs)"
        print(line, flush=True)
        with open(RUNS / domain / "align.txt", "a") as f:
            f.write(line + "\n")


def _distinct_alignment(a, b, held, caps):
    """``metrics.alignment`` on the held rows, plus ``cR@1``, the R@1 over distinct texts."""
    import torch.nn.functional as F

    try:
        r = metrics.alignment(a, b, held)
    except torch.linalg.LinAlgError:  # SVD fails on tiny subsets: jitter
        b = b + 1e-9 * torch.randn(b.shape, generator=torch.Generator().manual_seed(0), dtype=b.dtype).to(b.device)
        r = metrics.alignment(a, b, held)
    va, vb = a[~held], b[~held]
    ta, tb = a[held] - va.mean(0), b[held] - vb.mean(0)
    rot = ta @ metrics.procrustes(va - va.mean(0), vb - vb.mean(0))
    hc = [c for c, h in zip(caps, held.tolist()) if h]
    uniq = sorted(set(hc))
    first = torch.tensor([hc.index(u) for u in uniq])
    target = torch.tensor([uniq.index(c) for c in hc])
    sim = F.normalize(rot, dim=1) @ F.normalize(tb[first], dim=1).T
    true = sim[torch.arange(len(hc)), target]
    r["cR@1"] = ((sim >= true[:, None]).sum(1) - 1 == 0).float().mean().item()
    return r


def reward(domain, *specs, splits="5"):
    """PVS reward: alignment on random halvings of the validation pairs, appended to ``reward.txt``."""
    rows, img = pairs(domain), anchor(domain).double()
    val = ~torch.tensor(rows.test.to_numpy())
    a, texts = img[val], [c[0] for c, v in zip(rows.captions, val.tolist()) if v]
    caps = [" ".join(str(t).split()) for t in texts]
    for spec in specs:
        name, model = spec.split("=", 1)
        b, rs = features.embed_texts(model, texts).double(), []
        for s in range(int(splits)):
            held = torch.zeros(len(a), dtype=torch.bool)
            held[torch.randperm(len(a), generator=torch.Generator().manual_seed(s))[: len(a) // 2]] = True
            rs.append(_distinct_alignment(a, b, held, caps))
        m = {k: sum(r[k] for r in rs) / len(rs) for k in ("mknn", "R@1", "R@5", "cR@1")}
        line = (  # the pick: highest cR@1, mknn breaking ties
            f"{domain} [{anchor_name(domain)}] {name}: reward mknn {m['mknn']:.4f} R@1 {m['R@1']:.4f} R@5 {m['R@5']:.4f}"
            f" cR@1 {m['cR@1']:.4f} ({len(a)} val pairs, {splits} halvings)"
        )
        print(line, flush=True)
        with open(RUNS / domain / "reward.txt", "a") as f:
            f.write(line + "\n")


def stability(domain, *specs, draws="50"):
    """How often each candidate wins the reward on random subsets of the validation pairs (``stability.txt``)."""
    rows, img = pairs(domain), anchor(domain).double()
    val = ~torch.tensor(rows.test.to_numpy())
    a, texts = img[val], [c[0] for c, v in zip(rows.captions, val.tolist()) if v]
    caps = [" ".join(str(t).split()) for t in texts]
    names, emb = zip(*[(n, features.embed_texts(m, texts).double()) for n, m in (s.split("=", 1) for s in specs)])
    for n in [k for k in (25, 50, 100, 200) if k < len(a)] + [len(a)]:
        wins = dict.fromkeys(names, 0)
        for s in range(int(draws)):
            g = torch.Generator().manual_seed(s)
            idx = torch.randperm(len(a), generator=g)[:n]
            held = torch.zeros(n, dtype=torch.bool)
            held[torch.randperm(n, generator=g)[: n // 2]] = True
            r = [_distinct_alignment(a[idx], b[idx], held, [caps[i] for i in idx.tolist()])["cR@1"] for b in emb]
            wins[names[max(range(len(r)), key=r.__getitem__)]] += 1
        line = f"{domain} n={n}: " + " | ".join(f"{k} {v / int(draws):.2f}" for k, v in wins.items())
        print(line, flush=True)
        with open(RUNS / domain / "stability.txt", "a") as f:
            f.write(line + "\n")


def _objective(m, x, y, n=2_000):
    """Unpaired objective: mean cosine of the optimal matching of ``n`` mapped pool inputs to ``n`` texts."""
    from scipy.optimize import linear_sum_assignment

    c = m.similarity(x[:n], y[:n]).numpy()
    r, k = linear_sum_assignment(-c)
    return float(c[r, k].mean())


def zeropair(domain, spec, text_domain="", n="20000", *seeds):
    """Wasserstein Procrustes maps between the pool and the corpus, one per seed, scored on the test pairs.

    ``name+val`` adds the validation pairs as known pairs, ``name+k<k>[d<d>][w<w>]`` the k pairs of
    ``fit:<pairs>:<k>:<d>``, each weighing ``w`` pseudo-pairs. Run with the ``runs/pairfree_venv`` python."""
    from unpaired_rosetta import wasserstein_procrustes as wpm
    from unpaired_rosetta.randomness import Randomness
    from unpaired_rosetta.wasserstein_procrustes import WassersteinProcrustes

    from prh import pairfree

    name, model = spec.split("=", 1)
    x, y = pool(domain, int(n)), corpus(text_domain or domain, model, int(n))
    rows = pairs(domain)
    test = torch.tensor(rows.test.to_numpy())
    tx, ty = anchor(domain)[test], features.embed_texts(model, [c[0] for c in rows.captions[rows.test]])
    known = (anchor(domain)[~test], features.embed_texts(model, [c[0] for c in rows.captions[~rows.test]]))
    known = known if name.endswith("+val") else (None, None)
    if "+k" in name:  # +k<k>[d<d>][w<w>]: the pairs of fit:<pairs>:<k>:<d>
        k, d, w = __import__("re").fullmatch(r"(\d+)(?:d(\d+))?(?:w(\d+))?", name.rsplit("+k", 1)[1]).groups()
        k, d, src = int(k), int(d or 0), "coco-train" if domain.startswith("coco-karpathy") else f"{domain}-train"
        allfit, pick = fit_rows(f"fit:{src}:{k}:{d}")
        fit = allfit.iloc[pick.numpy()]
        fa = torch.load(RUNS / domain / f"fit-{src}-{anchor_name(domain).replace('/', '_')}.pt", mmap=True)[pick]
        known = (fa.clone(), features.embed_texts(model, [c[0] for c in fit.captions]))
        if w:  # patched in the module, which every refinement step calls

            def procrustes(mx, my, px, py, w=float(w)):
                c = mx.T @ my
                return wpm.polar(c if px is None else c + (w * px.T) @ py)

            wpm.procrustes = procrustes
    for seed in [int(s) for s in seeds] or pairfree.SEEDS[:3]:
        wp = WassersteinProcrustes(num_workers=8).fit(x, y, *known, Randomness(seed))
        m = pairfree.Map(wp.weight, wp.mean_x, wp.mean_y)
        m.save(RUNS / domain / f"map-{name}-wp-s{seed}.pt", model=model, text_domain=text_domain or domain)
        r = pairfree.scores(m, tx, ty, seed)
        line = f"{domain} [{anchor_name(domain)}] {name} text={text_domain or domain} seed {seed}: objective {_objective(m, x, y):.4f} FOSCTTM {r['foscttm']:.3f} R@1 {r['R@1']:.3f} R@5 {r['R@5']:.3f}"
        print(line, flush=True)
        with open(RUNS / domain / "zeropair.txt", "a") as f:
            f.write(line + "\n")


def fit_rows(mapping):
    """The pairs of ``fit:<pairs>:<k>[:<d>]`` in seed-0 shuffled order, and the positions of its k pairs (draw d; d >= 100:
    the pairs chosen from the anchor, scripts/select_pairs.py)."""
    _, src, k, *draw = mapping.split(":")
    allfit = pd.read_parquet(DATA / src / "val.parquet").sample(frac=1, random_state=0)
    d = int(draw[0]) if draw else 0
    if d >= 100:
        return allfit, torch.tensor(json.loads((DATA / src / f"select-k{k}-d{d}.json").read_text()))
    return allfit, torch.arange(int(k)) if d == 0 else torch.randperm(len(allfit), generator=torch.Generator().manual_seed(d))[: int(k)]


def fit_pairs(domain, mapping):
    """The k pairs of a ``fit:`` map and their anchor features."""
    src = mapping.split(":")[1]
    allfit, pick = fit_rows(mapping)
    path = RUNS / domain / f"fit-{src}-{anchor_name(domain).replace('/', '_')}.pt"
    if not path.exists():  # every pair of the set, shuffled
        _save(_embed(anchor_name(domain), allfit.path.tolist()), path)
    return allfit.iloc[pick.numpy()], torch.load(path)[pick]


def rotation(domain, model, mapping, text_domain=""):
    """The rotation from the domain's anchor features into the space of text encoder ``model``.

    ``mapping``: ``fit:<pairs domain>:<k>[:<d>]``, ``val``, ``valref``, ``random`` or ``constant``."""
    from prh.align import Rotation

    rows, text_domain = pairs(domain), text_domain or domain
    mu_a, mu_b = pool(domain).double().mean(0), corpus(text_domain, model).double().mean(0)
    if mapping.startswith("fit:"):
        fit, fa = fit_pairs(domain, mapping)
        fa = fa.double()
        fb = features.embed_texts(model, [c[0] for c in fit.captions]).double()
        return Rotation.fit(fa, fb, mu_a, mu_b)
    a, test = anchor(domain).double(), torch.tensor(rows.test.to_numpy())
    b = features.embed_texts(model, [c[0] for c in rows.captions[~rows.test]]).double()
    rot = Rotation.fit(a[~test], b, mu_a, mu_b)
    if mapping == "valref":  # refined by optimal transport, pool to corpus
        rot = rot.refine(pool(domain).double(), corpus(text_domain, model).double())
    if mapping == "random":
        rot.R = torch.linalg.qr(torch.randn(rot.R.shape, dtype=rot.R.dtype, generator=torch.Generator().manual_seed(0)))[0]
    return rot


def retrieval(text_domain, model, n=200_000):
    """Retrieval candidates: up to ``n`` corpus texts, their mean and their unit directions about it."""
    y, texts = corpus(text_domain, model, n=n, texts=True)
    y = y.double()
    return y.mean(0), torch.nn.functional.normalize(y - y.mean(0), dim=1), texts


def project(z, memory, model, tau, n=200_000):
    """DeCap's memory projection (``prh.align.project``) onto ``memory``'s corpus."""
    from prh.align import project as onto

    y = corpus(memory, model, n=n).double()
    return onto(z.double(), y, y.mean(0), float(tau))


@torch.no_grad()
def caption(domain, decoder, mapping, beam="3", tag="", text_domain="", split="test"):
    """Caption the test rows through ``mapping`` with a text-only decoder (or retrieval) and score them.

    ``mapping``: ``val``, ``valref``, ``fit:<pairs>:<k>``, a saved zero-pair map, ``direct``, or the baselines
    ``random``, ``constant`` and ``consensus``; ``@<tau>[:<memory>]`` adds :func:`project`. Scores go to
    ``captions.txt``."""
    import json

    from prh import pairfree
    from prh.captioner import checkpoint
    from prh.models import load_decoder

    if decoder == "none":  # consensus: no network
        ckpt, dec, model = None, None, None
    elif decoder.startswith("retrieve="):  # retrieval: no decoder
        ckpt, dec, model = Path(decoder.removeprefix("retrieve=")), None, decoder.removeprefix("retrieve=")
    else:
        ckpt = checkpoint(decoder)
        dec = load_decoder(ckpt).to(features.DEVICE).eval()
        model = str(torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)["hyper_parameters"]["encoder"])
    mapping, _, proj = mapping.partition("@")
    rows = pairs(domain)
    if split == "val":
        zero_pair = mapping.endswith(".pt")  # fitted on no pair
        assert mapping.startswith("fit:") or mapping == "direct" or zero_pair, "val rows score only a map fitted elsewhere"
        rows = rows.assign(test=~rows.test)
    test = torch.tensor(rows.test.to_numpy())
    a = anchor(domain).double()
    text_domain = text_domain or domain
    preds = []
    if mapping == "consensus":
        texts = pd.read_parquet(DATA / text_domain / "text.parquet").text
        z = torch.zeros(int(test.sum()), 1)  # placeholder rows
        preds = [metrics.consensus(texts.sample(min(2000, len(texts)), random_state=0).tolist())] * len(z)
    elif mapping == "direct":  # a decoder trained on anchor features
        assert dec is not None and dec.mu.shape[0] == a.shape[1], f"direct: the decoder must read {a.shape[1]}-d anchor features"
        z = a[test]
    elif mapping.startswith("fit:") or mapping in ("val", "valref", "random", "constant"):
        rot = rotation(domain, model, mapping, text_domain)
        z = rot(a[test])
        if mapping == "constant":
            z = rot.mu_b.expand(len(z), -1).clone()
    else:
        m, meta = pairfree.Map.load(mapping), torch.load(mapping)
        text_domain = meta.get("text_domain", domain)
        y = corpus(text_domain, meta["model"]).double()
        z = y.mean(0) + m.transform(a[test]).double() * (y - y.mean(0)).norm(dim=1).median()
    if proj:
        tau, _, memory = proj.partition(":")
        z = project(z, memory or text_domain, model, float(tau))
    if dec is None and mapping == "constant":  # the most central corpus text
        y, texts = corpus(text_domain, model, n=200_000, texts=True)
        preds = [texts[int((y.double() - y.double().mean(0)).norm(dim=1).argmin())]] * len(z)
    elif dec is None and not preds:
        mu, y, texts = retrieval(text_domain, model)
        preds = [texts[i] for i in (torch.nn.functional.normalize(z - mu, dim=1) @ y.T).argmax(1).tolist()]
    b, _, s = str(beam).partition("+")  # <beam>+<samples>: their consensus
    b, s = int(b), int(s or 0)
    # partial captions are saved every 10 chunks for preempted jobs; chunks are seeded
    part = RUNS / domain / f".partial-{split}-{tag or Path(str(mapping)).stem}-{beam}.pt"
    if dec is not None and part.exists():
        preds = torch.load(part)
    size = 16 if s else 256
    for k, chunk in enumerate(z.split(size) if dec is not None else []):
        if k * size < len(preds):
            continue
        torch.manual_seed(0)
        more = dict(nbest=b, samples=s) if s else {}
        drafts = dec.generate(dec.condition(chunk.to(features.DEVICE)), max_len=MAX_NEW, beam=b, **more)
        preds += [metrics.consensus(drafts[i : i + b + s]) for i in range(0, len(drafts), b + s)] if s else drafts
        if k % 10 == 9:
            _save(preds, part)
    part.unlink(missing_ok=True)
    refs = [list(c) for c in rows.captions[rows.test]]
    sys.path.append(str(Path(__file__).resolve().parents[1] / "runs/pylib"))  # pycocoevalcap, last on the path
    r = metrics.caption_scores(preds, refs, more=shutil.which("java") is not None)  # METEOR runs java
    tag = tag or Path(str(mapping)).stem
    name = "none" if ckpt is None else "retrieve" if dec is None else Path(ckpt).parent.parent.name
    where = f"{domain} [VAL rows]" if split == "val" else domain
    line = f"{where} [{anchor_name(domain)}] decoder={name} map={tag} beam {beam}: " + " ".join(
        f"{k} {v:.4f}" for k, v in r.items()
    )
    if "dataset" in rows:  # pooled benchmarks, each also alone
        test_rows = rows[rows.test].reset_index(drop=True)
        for name_, g in test_rows.groupby("dataset"):
            r_ = metrics.caption_scores([preds[i] for i in g.index], [refs[i] for i in g.index])
            line += f" | {name_} BLEU-4 {r_['BLEU-4']:.4f} CIDEr {r_['CIDEr']:.4f}"
    print(line, flush=True)
    with open(RUNS / domain / "captions.txt", "a") as f:
        f.write(line + "\n")
    out = [{"path": p, "pred": c, "refs": rf} for p, c, rf in zip(rows.path[rows.test], preds, refs)]
    (RUNS / domain / f"captions-{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"align": align, "reward": reward, "stability": stability, "zeropair": zeropair, "caption": caption}[sys.argv[1]](*sys.argv[2:])
