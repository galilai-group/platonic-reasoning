"""Captioners, readers, question-answering decoders and text JEPAs of the model zoo, read from packed folders.

Pipeline: frozen anchor -> map fitted on k pairs -> Platonic JEPA space -> text-only decoder or nearest corpus texts."""

import json
import re
from functools import cached_property
from pathlib import Path

import platonic  # noqa: F401  (puts a prh-proof checkout next to the repository, if any, before an installed prh)

from .anchors import embed


def _snapshot(name_or_path, revision=None, ignore=None):
    """A local folder as is, or a Hugging Face repo id downloaded (``huggingface_hub.snapshot_download``)."""
    if Path(name_or_path).is_dir():
        return Path(name_or_path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name_or_path, revision=revision, ignore_patterns=ignore))


def load_map(path):
    """A rotation (``prh.align.Rotation``) or anchored Wasserstein Procrustes map from safetensors."""
    from safetensors.torch import load_file

    d = load_file(str(path))
    if "W" in d:
        from platonic.levels import WPMap

        return WPMap(**d)
    from prh.align import Rotation

    return Rotation(**d)


def load_corpus(path):
    """A retrieval corpus: ``mu``, unit directions ``y``, and ``texts`` (the ``.texts.json`` beside it)."""
    from safetensors.torch import load_file

    d = load_file(str(path))
    d["texts"] = json.loads(Path(path).with_suffix(".texts.json").read_text())
    return d


def load_decoder(folder):
    """A text-only decoder: the fine-tuned language model ``lm/`` and its soft prompt."""
    from safetensors.torch import load_file

    from prh.models import LMDecoder

    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    dec = LMDecoder(str(folder / cfg["lm"]), cfg["cond_dim"], cfg["n_prefix"], pretrained=True, n_slots=cfg.get("n_slots", 1))  # fp32, as evaluated
    missing, unexpected = dec.load_state_dict(load_file(folder / "prefix.safetensors"), strict=False)
    assert not unexpected and all(k.startswith("lm.") for k in missing), (missing, unexpected)
    return dec.eval()


class PlatonicCaptioner:
    """A captioner repo: ``config.json``, the map, and a text-only decoder or a retrieval corpus.

        cap = PlatonicCaptioner.from_pretrained("galilai-group/platonic-captioner-photo")
        cap.caption(["photo.jpg"])                    # [[(caption, cosine or None), ...]] per input
    """

    def __init__(self, folder):
        self.dir = Path(folder)
        self.config = self.manifest = json.loads((self.dir / "config.json").read_text())
        self.anchor, self.rot = self.config["anchor"], load_map(self.dir / "rotation.safetensors")
        levels = self.config.get("levels", [])
        self.levels = {lv["pairs"]: load_map(self.dir / lv["file"]) for lv in levels} or {self.config["pairs"]: self.rot}
        loaded = {f: load_corpus(self.dir / f) for f in {lv["corpus"] for lv in levels if lv.get("corpus")}}
        self.corpora = {lv["pairs"]: loaded[lv["corpus"]] for lv in levels if lv.get("corpus")}
        self.dec = self.corpus = None
        if self.config.get("decoder"):
            from prh import features

            self.dec = load_decoder(self.dir / self.config["decoder"]).to(features.DEVICE)
        else:
            self.corpus = load_corpus(self.dir / self.config["corpus"]["file"])

    @classmethod
    def from_pretrained(cls, name_or_path, revision=None, jepa=False):
        """Load a local folder or Hugging Face repo (``jepa=True`` also fetches ``text_jepa/``)."""
        return cls(_snapshot(name_or_path, revision, None if jepa else ["text_jepa/*"]))

    def embed(self, inputs):
        """Anchor features ``[N, d]`` of PIL images or file paths, with the domain's preprocessing."""
        return embed(self.anchor, inputs)

    def __call__(self, a, k=3, pairs=None):
        """Captions of features ``a`` through the map of ``pairs`` pairs, up to ``k`` ``(text, cosine)`` per row."""
        import torch
        import torch.nn.functional as F

        from prh import features, metrics

        with torch.no_grad():
            z = (self.rot if pairs is None else self.levels[pairs])(torch.as_tensor(a).double())
            if self.dec is not None:
                b, s, out = self.config["beam"], self.config.get("samples", 0), []
                for chunk in z.split(1 if s else 256):  # one row at a time with samples: one caption per photo
                    torch.manual_seed(0)
                    more = dict(nbest=b, samples=s) if s else {}
                    c = self.dec.condition(chunk.to(features.DEVICE))
                    drafts = self.dec.generate(c, max_len=self.config.get("max_new_tokens", 64), beam=b, **more)
                    out += [metrics.consensus(drafts)] if s else drafts
                return [[(c, None)] for c in out]
            c = self.corpora.get(pairs) or self.corpus  # a level through a saved map retrieves from its own corpus
            sim = F.normalize((z - c["mu"]).float(), dim=1) @ c["y"].T
            top = sim.topk(k, dim=1)
            return [[(c["texts"][i], v) for i, v in zip(ix.tolist(), vs.tolist())] for ix, vs in zip(top.indices, top.values)]

    def caption(self, inputs, k=3, pairs=None):
        """Captions of raw inputs: :meth:`embed`, then :meth:`__call__`."""
        return self(self.embed(inputs), k=k, pairs=pairs)


class PlatonicDecoder:
    """A question-answering decoder repo: a text-only language model answering from a Platonic JEPA vector.

        dec = PlatonicDecoder.from_pretrained("galilai-group/platonic-decoder-vqa")
        dec.answer(["What color is the bus?"], z)      # z: [N, 768] vectors in the Platonic JEPA's space
    """

    def __init__(self, folder):
        self.dir = Path(folder)
        f = self.dir / "config.json"
        self.config = json.loads(f.read_text()) if f.exists() else {}
        self._loaded = {}

    @classmethod
    def from_pretrained(cls, name_or_path, revision=None):
        return cls(_snapshot(name_or_path, revision))

    @cached_property
    def decoders(self):
        """``{pairs or None: folder name}``: ``decoder-k10/`` serves 10 pairs, a lone ``decoder/`` every input."""
        out = {}
        for p in sorted(self.dir.glob("decoder*/config.json")):
            k = p.parent.name.removeprefix("decoder").removeprefix("-k")
            out[int(k) if k.isdigit() else None] = p.parent.name
        return out

    @cached_property
    def maps(self):
        """``{pairs: path}`` of the shipped rotations."""
        return {int(re.search(r"-k(\d+)$", p.stem)[1]): p for p in sorted(self.dir.glob("maps/rotation-k*.safetensors"))}

    def decoder(self, pairs=None):
        """The decoder of ``pairs`` (or the repo's only one), loaded once, with its ``config.json`` as ``.info``."""
        from prh import features

        name = self.decoders.get(pairs) or self.decoders.get(None) or (len(self.decoders) == 1 and next(iter(self.decoders.values())))
        if not name:
            raise KeyError(f"no decoder for pairs={pairs}: {self.decoders}")
        if name not in self._loaded:
            dec = load_decoder(self.dir / name).to(features.DEVICE)
            dec.info = json.loads((self.dir / name / "config.json").read_text())
            self._loaded[name] = dec
        return self._loaded[name]

    def map(self, features, pairs):
        """Anchor features -> the Platonic JEPA's space, through the rotation fitted on ``pairs`` pairs."""
        import torch

        return load_map(self.maps[int(pairs)])(torch.as_tensor(features).double())

    def answer(self, questions, z=None, *, features=None, pairs=None, max_new_tokens=None, batch=32):
        """Greedy answers, one per question, from the rows of ``z`` (one row serves all) or of ``features``
        mapped at ``pairs``."""
        import torch

        from prh import features as F

        questions = [questions] if isinstance(questions, str) else list(questions)
        z = torch.as_tensor(self.map(features, pairs) if z is None else z).float()
        z = z.expand(len(questions), *z.shape[1:]) if len(z) == 1 else z
        dec = self.decoder(pairs)
        prompts = [dec.info["prompt"].format(question=q.strip()) for q in questions]
        n, out = max_new_tokens or dec.info["max_new_tokens"], []
        with torch.no_grad():
            c = dec.condition(z.to(F.DEVICE))
            for s in range(0, len(prompts), batch):
                out += dec.generate(c[s : s + batch], max_len=n, prompts=prompts[s : s + batch])
        return out


class PlatonicJEPA:
    """A Platonic text JEPA: last-layer ``[CLS]`` over 64 tokens; ``mean.safetensors`` (if any) centres it for MTEB."""

    def __init__(self, folder):
        from transformers import AutoModel, AutoTokenizer

        self.dir = Path(folder)
        self.config = json.loads((self.dir / "config.json").read_text())
        self.max_length = (self.config.get("platonic_jepa") or {}).get("max_length", 64)
        self.tok = AutoTokenizer.from_pretrained(self.dir)
        self.net = AutoModel.from_pretrained(self.dir, add_pooling_layer=False).eval()
        m = self.dir / "mean.safetensors"
        self.mean = None
        if m.exists():
            from safetensors.torch import load_file

            self.mean = load_file(str(m))["mean"]

    @classmethod
    def from_pretrained(cls, name_or_path, revision=None):
        return cls(_snapshot(name_or_path, revision))

    def embed(self, texts, batch=64, center=False):
        """Embeddings ``[N, d]`` of texts; ``center``: minus the shipped mean."""
        import torch

        texts, out = [texts] if isinstance(texts, str) else list(texts), []
        if not texts:
            return torch.empty((0, self.net.config.hidden_size))
        device = next(self.net.parameters()).device
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                t = self.tok(texts[i : i + batch], truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
                t = {k: v.to(device) for k, v in t.items()}
                out.append(self.net(**t).last_hidden_state[:, 0].cpu())
        e = torch.cat(out)
        return e - self.mean if center and self.mean is not None else e
