"""Temporal episodic memory grounded by a Platonic JEPA encoder and lexical BM25 retrieval.

Combines centered dense embeddings (from :class:`PlatonicJEPA`, :class:`PlatonicReasoner`, a custom encoder, or
precomputed vectors) with exact lexical BM25 matching, chronological ordering for state updates, and relevance-gated
abstention. Base-install compatible (standard library, numpy, safetensors).

    from platonic_reasoning import EpisodicMemory, PlatonicJEPA, OpenAIChat

    jepa = PlatonicJEPA.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l")
    mem = EpisodicMemory(jepa)
    mem.add("Run 1 used dt=0.01 on a 128x128 grid.", timestamp="2026-01-10")
    mem.add("Updated Run 1 to dt=0.005 after stability checks.", timestamp="2026-02-14")
    hits = mem.retrieve("What timestep does Run 1 use?")
    mem.ask("What timestep does Run 1 use?", entries=hits, client=OpenAIChat(...))
"""

import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .reasoner import OpenAIChat, _array, _normalize

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "that", "the", "their", "them", "there",
    "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your",
})


def _tokenize(text):
    """Lowercase alphanumeric tokens, preserving numbers and short identifiers."""
    return _TOKEN_RE.findall(str(text).lower())


def _content_tokens(text):
    """Non-stopword tokens of ``text``, falling back to all tokens if every token is a stopword."""
    toks = _tokenize(text)
    filtered = [t for t in toks if t not in _STOPWORDS]
    return filtered or toks


def _encode(encoder, texts):
    """Run ``PlatonicJEPA``, ``PlatonicReasoner`` or any ``texts -> [N, d]`` callable and return float64 ``[N, d]``."""
    import numpy as np

    if hasattr(encoder, "embed") and callable(encoder.embed):
        try:
            vecs = encoder.embed(texts, center=False)
        except TypeError:
            vecs = encoder.embed(texts)
    elif hasattr(encoder, "embed_texts") and callable(encoder.embed_texts):
        vecs = encoder.embed_texts(texts)
    elif callable(encoder):
        vecs = encoder(texts)
    else:
        raise TypeError(f"encoder must be a PlatonicJEPA, PlatonicReasoner, or callable, got {type(encoder).__name__}")
    arr = _array(vecs)
    return arr[None] if arr.ndim == 1 else np.asarray(arr, dtype=np.float64)


@dataclass(frozen=True)
class MemoryEntry:
    """One stored episode with optional timestamp, insertion order and free-form metadata."""

    text: str
    timestamp: str = ""
    turn: int = 0
    metadata: dict = field(default_factory=dict)


class EpisodicMemory:
    """Hybrid dense-JEPA + lexical-BM25 episodic memory with chronological ordering and abstention gating.

    Works with a :class:`PlatonicJEPA` or :class:`PlatonicReasoner` encoder, any callable ``texts -> [N, d]``,
    precomputed vectors, or text-only BM25 in the base install without torch.
    """

    def __init__(self, encoder=None, *, mean=None, center=True, alpha=0.55, recency_weight=0.05,
                 min_score=0.25, min_lex_overlap=1, dense_bypass=0.65, k1=1.5, b=0.75):  # fmt: skip
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.encoder = encoder
        if mean is None and encoder is not None and getattr(encoder, "mean", None) is not None:
            mean = encoder.mean
        self.mean = None if mean is None else _array(mean).reshape(-1)
        self.center = bool(center)
        self.alpha = float(alpha)
        self.recency_weight = float(recency_weight)
        self.min_score = float(min_score)
        self.min_lex_overlap = int(min_lex_overlap)
        self.dense_bypass = float(dense_bypass)
        self.k1 = float(k1)
        self.b = float(b)
        self._entries: list[MemoryEntry] = []
        self._tokens: list[list[str]] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()
        self._vectors = None
        self._next_turn = 0

    def __len__(self):
        return len(self._entries)

    @property
    def entries(self):
        """Stored :class:`MemoryEntry` records in insertion order."""
        return list(self._entries)

    def _append_vectors(self, vecs):
        import numpy as np

        arr = _array(vecs)
        if arr.ndim == 1:
            arr = arr[None]
        if self._vectors is None:
            if self._entries:
                raise ValueError("cannot mix vectorized and unvectorized entries in the same EpisodicMemory")
            self._vectors = arr
        else:
            if arr.shape[1] != self._vectors.shape[1]:
                raise ValueError(f"vector width {arr.shape[1]} does not match memory width {self._vectors.shape[1]}")
            self._vectors = np.concatenate([self._vectors, arr], axis=0)

    def add(self, text, *, vector=None, timestamp="", metadata=None):
        """Append one episode and return the created :class:`MemoryEntry`."""
        return self.add_many([text], vectors=None if vector is None else [vector],
                             timestamps=[timestamp], metadatas=[metadata])[0]  # fmt: skip

    def add_many(self, texts, *, vectors=None, timestamps=None, metadatas=None):
        """Append multiple episodes in one batched encode call and return the created entries."""
        texts = [str(t) for t in texts]
        if not texts:
            return []
        n = len(texts)
        ts = [""] * n if timestamps is None else list(timestamps)
        mds = [None] * n if metadatas is None else list(metadatas)
        if len(ts) != n or len(mds) != n:
            raise ValueError("texts, timestamps and metadatas must have the same length")
        if vectors is not None:
            vecs = _array(vectors)
            if vecs.ndim == 1:
                vecs = vecs[None]
            if len(vecs) != n:
                raise ValueError(f"got {len(vecs)} vectors for {n} texts")
            self._append_vectors(vecs)
        elif self.encoder is not None:
            self._append_vectors(_encode(self.encoder, texts))
        elif self._vectors is not None:
            raise ValueError("memory holds vectors; provide vectors or attach an encoder")

        added = []
        for text, t_stamp, meta in zip(texts, ts, mds):
            entry = MemoryEntry(text=text, timestamp=str(t_stamp or ""), turn=self._next_turn,
                                metadata=dict(meta) if meta else {})  # fmt: skip
            self._next_turn += 1
            toks = _content_tokens(text)
            tf = Counter(toks)
            self._entries.append(entry)
            self._tokens.append(toks)
            self._tfs.append(tf)
            for term in tf:
                self._df[term] += 1
            added.append(entry)
        return added

    def _bm25_and_coverage(self, query):
        import numpy as np

        n = len(self._entries)
        q_toks = _content_tokens(query)
        q_unique = list(dict.fromkeys(q_toks))
        if not q_unique or n == 0:
            zeros = np.zeros(n, dtype=np.float64)
            return zeros, zeros, np.zeros(n, dtype=np.int64)

        avgdl = max(sum(len(t) for t in self._tokens) / n, 1.0)
        bm25 = np.zeros(n, dtype=np.float64)
        overlap = np.zeros(n, dtype=np.int64)
        for term in q_unique:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf_doc in enumerate(self._tfs):
                tf = tf_doc.get(term, 0)
                if tf:
                    overlap[i] += 1
                    dl = len(self._tokens[i])
                    denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                    bm25[i] += idf * (tf * (self.k1 + 1.0)) / denom

        bm25_sat = bm25 / (bm25 + 2.0)
        cov = overlap / float(len(q_unique))
        return bm25_sat, cov, overlap

    def _dense_scores(self, query, vector=None):
        import numpy as np

        if self._vectors is None:
            return None
        if vector is not None:
            q_vec = _array(vector).reshape(1, -1)
        elif self.encoder is not None:
            q_vec = _encode(self.encoder, [query])
        else:
            return None
        if q_vec.shape[1] != self._vectors.shape[1]:
            raise ValueError(f"query vector width {q_vec.shape[1]} does not match memory width {self._vectors.shape[1]}")

        vecs = self._vectors
        if self.mean is not None:
            mu = self.mean
            vecs, q_vec = vecs - mu, q_vec - mu
        elif self.center and len(vecs) >= 3:
            mu = vecs.mean(axis=0)
            vecs, q_vec = vecs - mu, q_vec - mu

        cos = (_normalize(q_vec) @ _normalize(vecs).T)[0]
        return np.clip(cos, 0.0, 1.0)

    def retrieve(self, query, *, vector=None, k=5, min_score=None, min_lex_overlap=None,
                 dense_bypass=None, chronological=True):  # fmt: skip
        """Retrieve up to ``k`` relevant ``(MemoryEntry, score)`` pairs, chronologically ordered by default.

        Returns ``[]`` when no entry passes the relevance gate (zero-token abstention).
        """
        import numpy as np

        n = len(self._entries)
        if n == 0 or k <= 0:
            return []

        min_score = self.min_score if min_score is None else float(min_score)
        min_lex = self.min_lex_overlap if min_lex_overlap is None else int(min_lex_overlap)
        bypass = self.dense_bypass if dense_bypass is None else float(dense_bypass)

        bm25_sat, cov, overlap = self._bm25_and_coverage(query)
        dense = self._dense_scores(query, vector=vector)

        if dense is not None:
            lex = 0.5 * bm25_sat + 0.5 * cov
            base = self.alpha * dense + (1.0 - self.alpha) * lex
        else:
            base = 0.55 * bm25_sat + 0.45 * cov

        chrono_order = sorted(range(n), key=lambda i: (self._entries[i].timestamp, self._entries[i].turn))
        recency = np.zeros(n, dtype=np.float64)
        denom = max(n - 1, 1)
        for rank, idx in enumerate(chrono_order):
            recency[idx] = rank / denom

        scores = base + self.recency_weight * recency * (base > 0.0)

        passed = []
        for i in range(n):
            if scores[i] < min_score:
                continue
            if dense is not None:
                if overlap[i] < min_lex and dense[i] < bypass:
                    continue
            else:
                if overlap[i] < max(1, min_lex):
                    continue
            passed.append(i)

        if not passed:
            return []

        passed.sort(key=lambda i: (-float(scores[i]), -self._entries[i].turn))
        top = passed[: int(k)]
        if chronological:
            top.sort(key=lambda i: (self._entries[i].timestamp, self._entries[i].turn))
        return [(self._entries[i], float(scores[i])) for i in top]

    def context(self, entries, *, header="Episodic memory (oldest to newest):"):
        """Format retrieved ``(MemoryEntry, score)`` or ``MemoryEntry`` items without their scores."""
        if not entries:
            return ""
        lines = [header]
        for rank, item in enumerate(entries, start=1):
            entry = item[0] if isinstance(item, tuple) else item
            prefix = f"[{entry.timestamp}] " if entry.timestamp else ""
            lines.append(f"{rank}. {prefix}{entry.text}")
        return "\n".join(lines)

    def prompt(self, question, entries=None, *, strict_abstention=True, **retrieve_kw):
        """Build the user message for ``question`` grounded in ``entries`` (or retrieved on demand)."""
        hits = self.retrieve(question, **retrieve_kw) if entries is None else list(entries)
        if not hits:
            return question
        ctx = self.context(hits)
        if strict_abstention:
            inst = ("Answer using the chronological memory above (later entries supersede earlier ones). "
                    "If the memory does not contain the answer, say so clearly.")  # fmt: skip
        else:
            inst = "Answer using the chronological memory above (later entries supersede earlier ones)."
        return f"{ctx}\nQuestion: {question}\n{inst}"

    def messages(self, question, entries=None, *, system=None, strict_abstention=True, **retrieve_kw):
        """Build an OpenAI-format chat message list for ``question``."""
        content = self.prompt(question, entries=entries, strict_abstention=strict_abstention, **retrieve_kw)
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]

    def ask(self, question, *, entries=None, client=None, system=None, strict_abstention=True,
            vector=None, k=5, min_score=None, chronological=True, **params):  # fmt: skip
        """Answer ``question`` from episodic memory via :class:`OpenAIChat`, ``openai.OpenAI`` or any ``messages -> str``."""
        hits = (self.retrieve(question, vector=vector, k=k, min_score=min_score, chronological=chronological)
                if entries is None else list(entries))  # fmt: skip
        msgs = self.messages(question, entries=hits, system=system, strict_abstention=strict_abstention)
        client = client or OpenAIChat()
        if hasattr(client, "chat"):  # openai.OpenAI
            model = params.pop("model", None) or os.environ.get("PLATONIC_REASONER_MODEL")
            out = client.chat.completions.create(model=model, messages=msgs, **params)
            return (out.choices[0].message.content or "").strip()
        return client(msgs, **params)

    def save(self, folder):
        """Persist entries (``config.json``) and vectors (``embeddings.safetensors``, if any) to ``folder``."""
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        tensors = {}
        if self._vectors is not None:
            tensors["vectors"] = self._vectors
        if self.mean is not None:
            tensors["mean"] = self.mean
        if tensors:
            from safetensors.numpy import save_file

            save_file(tensors, str(p / "embeddings.safetensors"))
        cfg = {
            "kind": "episodic_memory",
            "alpha": self.alpha,
            "recency_weight": self.recency_weight,
            "min_score": self.min_score,
            "min_lex_overlap": self.min_lex_overlap,
            "dense_bypass": self.dense_bypass,
            "center": self.center,
            "k1": self.k1,
            "b": self.b,
            "has_embeddings": bool(tensors),
            "entries": [asdict(e) for e in self._entries],
        }
        (p / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, folder, encoder=None):
        """Reload a saved :class:`EpisodicMemory` from ``folder``, optionally attaching ``encoder`` for new writes/queries."""
        p = Path(folder)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        emb_file = p / "embeddings.safetensors"
        tensors = {}
        if emb_file.exists():
            from safetensors.numpy import load_file

            tensors = load_file(str(emb_file))
        mem = cls(
            encoder=encoder,
            mean=tensors.get("mean"),
            center=cfg.get("center", True),
            alpha=cfg.get("alpha", 0.55),
            recency_weight=cfg.get("recency_weight", 0.05),
            min_score=cfg.get("min_score", 0.25),
            min_lex_overlap=cfg.get("min_lex_overlap", 1),
            dense_bypass=cfg.get("dense_bypass", 0.65),
            k1=cfg.get("k1", 1.5),
            b=cfg.get("b", 0.75),
        )
        raw_entries = cfg.get("entries", [])
        if "vectors" in tensors:
            mem._vectors = _array(tensors["vectors"])
        for e in raw_entries:
            entry = MemoryEntry(
                text=e["text"],
                timestamp=e.get("timestamp", ""),
                turn=int(e.get("turn", len(mem._entries))),
                metadata=dict(e.get("metadata") or {}),
            )
            toks = _content_tokens(entry.text)
            tf = Counter(toks)
            mem._entries.append(entry)
            mem._tokens.append(toks)
            mem._tfs.append(tf)
            for term in tf:
                mem._df[term] += 1
            mem._next_turn = max(mem._next_turn, entry.turn + 1)
        return mem
