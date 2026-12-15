"""Platonic Reasoning, physics: ask a language model about a simulation that no model was ever paired with text.

A ridge map fitted on 100 pairs carries Walrus features into a text encoder trained on physics text alone; the
nearest descriptions of an unpaired corpus are the hypotheses a generalist language model answers from.

    from platonic_reasoning import PlatonicReasoner
    r = PlatonicReasoner.from_pretrained("galilai-group/platonic-reasoner-physics")   # or a local folder
    a = r.embed(["window.npy"])                     # Walrus features [N, 1408] (GPU; extra [physics])
    h = r.hypotheses(a[0])                          # [(description, cosine)] x 5, most similar first
    print(r.prompt("Which physical system is this, and what governs it?", h))
    r.ask("Which physical system is this?", hypotheses=h)   # any OpenAI-compatible endpoint, see OpenAIChat

The hypotheses need only numpy, safetensors and pyarrow. This file also ships alone in the model repository.
"""

import itertools
import json
import os
import urllib.request
from functools import cached_property
from pathlib import Path

HF_ROUTER = "https://router.huggingface.co/v1"


def _array(x):
    """Features as a float64 numpy array (torch tensor, array or lists)."""
    import numpy as np

    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().double().numpy()
    return np.asarray(x, dtype=np.float64)


def _normalize(x, eps=1e-12):
    """Rows scaled to unit norm."""
    import numpy as np

    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def ridge(Zk, Zq, E, gamma):
    """Linear-kernel ridge regression of ``E`` on ``Zk`` at ``Zq``, shrinkage ``gamma`` times the mean eigenvalue."""
    import numpy as np

    D = Zk.shape[1]
    K, kq = Zk @ Zk.T / D, Zq @ Zk.T / D
    lam = gamma * np.trace(K) / len(K)
    return kq @ np.linalg.solve(K + lam * np.eye(len(K), dtype=K.dtype), E)


class RidgeMap:
    """Anchor features -> text space: the ridge prediction, rescaled about the corpus mean."""

    def __init__(self, path, gamma):
        from safetensors.numpy import load_file

        d = load_file(str(path))
        self.Zk, self.E, self.mu_a, self.sd_a, self.mu, self.scale = (d[k] for k in ("Zk", "E", "mu_a", "sd_a", "mu", "scale"))
        self.gamma = float(gamma)

    def __call__(self, a):
        return self.mu + _normalize(ridge(self.Zk, (_array(a) - self.mu_a) / self.sd_a, self.E, self.gamma)) * self.scale


class OpenAIChat:
    """An OpenAI-format chat-completions endpoint (OpenAI, vLLM, TGI, Ollama, the Hugging Face router, ...).

    Defaults: ``$OPENAI_BASE_URL`` (else the HF router), ``$OPENAI_API_KEY`` (else ``$HF_TOKEN``) and
    ``$PLATONIC_REASONER_MODEL``; extra keyword arguments go into every request."""

    def __init__(self, model=None, base_url=None, api_key=None, timeout=180, **params):
        self.model = model or os.environ.get("PLATONIC_REASONER_MODEL")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or HF_ROUTER).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN")
        self.timeout, self.params = timeout, params

    def __call__(self, messages, **params):
        body = json.dumps({"model": self.model, "messages": messages} | self.params | params).encode()
        head = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=head)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        return (out["choices"][0]["message"].get("content") or "").strip()


class PlatonicReasoner:
    """A packed reasoner folder: ``config.json``, ``maps/``, ``corpus/`` and the text encoder ``jepa/``."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.config = json.loads((self.dir / "config.json").read_text())

    @classmethod
    def from_pretrained(cls, name_or_path, revision=None, jepa=False):
        """Load a local folder or Hugging Face repo (``jepa=True`` also fetches the text encoder)."""
        if Path(name_or_path).is_dir():
            return cls(name_or_path)
        from huggingface_hub import snapshot_download

        skip = [] if jepa else ["jepa/*"]
        r = cls(snapshot_download(name_or_path, revision=revision, ignore_patterns=skip))
        r._repo = (name_or_path, revision)  # the text encoder is fetched on first use
        return r

    @property
    def pairs(self):
        """Numbers of pairs with a shipped map."""
        return sorted(int(k) for k in self.config["maps"])

    @cached_property
    def maps(self):
        return {int(k): RidgeMap(self.dir / m["file"], m["gamma"]) for k, m in self.config["maps"].items()}

    @cached_property
    def corpus(self):
        """Distinct corpus texts, their unit directions about the corpus mean, and that mean."""
        import pyarrow.parquet as pq
        from safetensors.numpy import load_file

        c = self.config["corpus"]
        d = load_file(str(self.dir / c["directions"]))
        return {"texts": pq.read_table(self.dir / c["texts"]).column("text").to_pylist(), "dirs": d["directions"], "mean": d["mean"]}

    def map(self, features, pairs=None):
        """Anchor features ``[N, 1408]`` -> the text encoder's space ``[N, 384]`` (float64), by the map of ``pairs``."""
        a = _array(features)
        return self.maps[int(pairs or self.config["default_pairs"])](a[None] if a.ndim == 1 else a)

    def hypotheses(self, features, n=None, pairs=None):
        """The ``n`` nearest corpus descriptions of each input as ``[(text, cosine)]``, most similar first."""
        import numpy as np

        one = _array(features).ndim == 1
        c, n = self.corpus, int(n or self.config["prompt"]["n_hypotheses"])
        sim = _normalize(self.map(features, pairs) - c["mean"]) @ c["dirs"].T
        idx = np.argsort(-sim, axis=1, kind="stable")[:, : min(n, len(c["texts"]))]  # ties: the earlier text first
        out = [[(c["texts"][i], float(s[i])) for i in ix] for ix, s in zip(idx, sim)]
        return out[0] if one else out

    def context(self, hypotheses):
        """The hypotheses as the reasoner reads them: ranked, without their cosines."""
        p = self.config["prompt"]
        return p["context_header"] + "\n" + "\n".join(p["item"].format(rank=i + 1, text=t) for i, (t, *_) in enumerate(hypotheses))

    def prompt(self, question, hypotheses):
        """The user message of the reasoner: the hypotheses, then the question and the answer instruction."""
        p = self.config["prompt"]
        q = p["question"].format(modality=self.config["modality"], question=question, instruction=p["instruction"])
        return f"{self.context(hypotheses)}\n{q}"

    def messages(self, question, hypotheses):
        """The chat sent to the reasoner, with the system message of ``config.json`` if any."""
        system = self.config["reasoner"].get("system")
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": self.prompt(question, hypotheses)}]

    def ask(self, question, features=None, *, hypotheses=None, client=None, pairs=None, n=None, **params):
        """The reasoner's answer to ``question`` about ``features`` (or given ``hypotheses``).

        ``client``: an :class:`OpenAIChat` (default), an ``openai.OpenAI`` client or any ``messages -> str``; ``params``
        override the settings of ``config.json``."""
        h = hypotheses if hypotheses is not None else self.hypotheses(features, n=n, pairs=pairs)
        cfg, client = self.config["reasoner"], client or OpenAIChat()
        defaults = {"temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"]}
        if isinstance(client, OpenAIChat):  # settings given to the client win over config.json's
            defaults = {k: v for k, v in defaults.items() if k not in client.params}
        params, msgs = defaults | params, self.messages(question, h)
        if hasattr(client, "chat"):  # openai.OpenAI
            model = os.environ.get("PLATONIC_REASONER_MODEL") or cfg["model"]
            out = client.chat.completions.create(model=model, messages=msgs, **params)
            return (out.choices[0].message.content or "").strip()
        if isinstance(client, OpenAIChat) and not client.model:
            client.model = cfg["model"]
        return client(msgs, **params)

    def embed(self, inputs, **kw):
        """Anchor features ``[N, d]`` of raw inputs through ``platonic`` if installed, else :meth:`embed_simulation`."""
        try:
            from platonic_reasoning.anchors import embed
        except ImportError:  # the standalone module of the model repository
            import torch

            return torch.stack([self.embed_simulation(*(x if isinstance(x, tuple) else (x,)), **kw) for x in inputs])
        return embed(self.config["anchor"]["repo"], inputs, **kw)

    @cached_property
    def _walrus(self):
        import safetensors.torch
        from huggingface_hub import hf_hub_download
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        a = self.config["anchor"]
        cfg = OmegaConf.load(hf_hub_download(a["repo"], "extended_config.yaml", revision=a["revision"]))
        index = dict(cfg.data.field_index_map_override)
        cfg.model.gradient_checkpointing_freq = 0  # inference: no activation checkpointing (same weights)
        net = instantiate(cfg.model, n_states=max(index.values()) + 1)
        net.load_state_dict(safetensors.torch.load_file(hf_hub_download(a["repo"], "walrus.safetensors", revision=a["revision"])))
        return net.eval(), index, instantiate(cfg.trainer.revin)()

    def embed_simulation(self, window, fields=None, bcs=None, device=None):
        """Walrus features ``[1408]`` of one window: a ``.npy`` path with its ``.json`` sidecar, or an
        array ``[4, H, W, C]`` with ``fields`` and ``bcs``."""
        import numpy as np
        import torch
        from the_well.data.datasets import WellMetadata

        if isinstance(window, (str, Path)):
            meta = json.loads(Path(window).with_suffix(".json").read_text())
            window, fields, bcs = np.load(window), meta["fields"], meta["bcs"]
        x = np.asarray(window, dtype=np.float32)
        zero, chans, names, c = np.zeros_like(x[..., 0]), [], [], 0
        for order, group in enumerate(fields):  # z components are zero
            for f in group:
                for comp in ["".join(p) for p in itertools.product("xyz", repeat=order)]:
                    names.append(f"{f}_{comp}" if comp else f)
                    chans.append(zero if "z" in comp else x[..., c])
                    c += "z" not in comp
        assert c == x.shape[-1], f"{c} channels named by fields, {x.shape[-1]} in the window"
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net, index, revin = self._walrus
        net = net.to(device)
        x = torch.from_numpy(np.stack(chans, -1)[None, :, :, :, None])  # [1, T, H, W, 1, C]
        ids = torch.tensor([index[f] for f in names], device=device)
        meta = WellMetadata("physics", 3, tuple(x.shape[2:5]), [], [], {0: names}, {0: [], 1: [], 2: []}, [], 0, [], [])
        x = x.to(device).permute(1, 0, 5, 2, 3, 4)  # [T, B, C, H, W, 1]
        x = revin.normalize_stdmean(x, revin.compute_stats(x, meta, epsilon=1e-5))
        out = []

        class Stop(Exception):
            pass

        def hook(module, args, output):  # output[0]: [T, B, C, h, w, d]
            out.append(output[0][-1].float().mean((2, 3, 4)).cpu())
            raise Stop

        handle, precision = net.blocks[self.config["anchor"]["layer"]].register_forward_hook(hook), torch.get_float32_matmul_precision()
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.set_float32_matmul_precision("high")
        state = np.random.get_state()
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):
                torch.manual_seed(0)
                np.random.seed(0)
                try:
                    net(x, ids, [list(bcs) + [[2, 2]]], metadata=meta)
                except Stop:
                    pass
        finally:
            np.random.set_state(state)
            handle.remove()
            torch.set_float32_matmul_precision(precision)
        return out[0][0]

    @cached_property
    def _jepa(self):
        from transformers import AutoModel, AutoTokenizer

        path = self.dir / self.config["text_jepa"]["path"]
        if not (path / "config.json").exists() and getattr(self, "_repo", None):  # not downloaded yet: fetch it
            from huggingface_hub import snapshot_download

            repo, rev = self._repo
            path = Path(snapshot_download(repo, revision=rev, allow_patterns=[f"{self.config['text_jepa']['path']}/*"])) / self.config["text_jepa"]["path"]
        return AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path, add_pooling_layer=False).eval()

    def embed_texts(self, texts, batch=64):
        """Text-encoder embeddings ``[N, 384]`` (a torch tensor) of descriptions: last-layer ``[CLS]``, 64 tokens."""
        import torch

        tok, net = self._jepa
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            return torch.empty((0, net.config.hidden_size))
        L, device, out = self.config["text_jepa"]["max_length"], next(net.parameters()).device, []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                t = tok(texts[i : i + batch], truncation=True, max_length=L, padding="max_length", return_tensors="pt")
                t = {k: v.to(device) for k, v in t.items()}
                out.append(net(**t).last_hidden_state[:, 0].cpu())
        return torch.cat(out)

    def add_texts(self, texts):
        """Add descriptions to the corpus the hypotheses are drawn from (directions about the shipped corpus mean)."""
        import numpy as np

        c = self.corpus
        new = [t for t in dict.fromkeys(texts) if t not in set(c["texts"])]
        if new:
            c["dirs"] = np.concatenate([c["dirs"], _normalize(_array(self.embed_texts(new)) - c["mean"])])
            c["texts"] = c["texts"] + new
        return len(new)
