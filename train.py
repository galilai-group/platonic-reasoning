"""``prh-proof``'s ``train.py`` with more kinds of training data and LeJEPA options.

    python train.py --modality text --good-views --data lists:runs/lists/<name>.pt --epoch-size 29000 --cache-dir runs

``lists:<file>`` (positive lists), ``wikigen-<name>:<n_files>`` (rewrites), and for decoders ``qa:<table>`` and
``domaintext-<domain>``; ``--projector none`` and ``--pretrained [name]`` (see :func:`lejepa`).
"""

import argparse
import importlib.util
from pathlib import Path

import platonic
from platonic.data import Lists
from prh import data as prh_data

_training_set = prh_data.training_set


def training_set(spec, modality, caption_views=False, shard=(0, 1)):
    if spec.startswith("lists:"):
        return Lists(spec.removeprefix("lists:"), float(caption_views))
    if spec.startswith("wikigen-"):
        import pyarrow.parquet as pq

        kind, _, n = spec.partition(":")
        root = Path(__file__).resolve().parent / "runs/wikigen" / kind[len("wikigen-") :]
        prh_data.RECAP_PARAPHRASE = root / "data" / "train_data"  # every column is read from the block's own file
        keys = pq.read_schema(next(prh_data.RECAP_PARAPHRASE.glob("*.parquet"))).names
        return prh_data.RecapText(int(n), caption_views, root=root, shard=shard, keys=keys if caption_views else keys[:1])
    return _training_set(spec, modality, caption_views, shard)


prh_data.training_set = training_set


class Captions(prh_data.Captions):
    """Decoder texts, also from ``qa:<table>``, ``domaintext-<domain>`` and ``wikigen-<name>:<n_files>``."""

    fields = ["caption"]

    def __init__(self, spec):
        import pyarrow as pa
        import pyarrow.parquet as pq

        if spec.startswith("qa:"):  # qa:<table>: text, question, answer
            t = pq.read_table(Path(__file__).resolve().parent / spec[3:], columns=["text", "question", "answer"])
            self.texts, self.questions, self.answers = t["text"], t["question"], t["answer"]
            self.fields = ["caption", "question", "answer"]
            return
        if spec.startswith("domaintext-"):
            path = Path(__file__).resolve().parent / "data/domains" / spec.removeprefix("domaintext-") / "text.parquet"
            self.texts = pq.read_table(path, columns=["text"])["text"]
            return
        if not spec.startswith("wikigen-"):
            return super().__init__(spec)
        kind, _, n = spec.partition(":")
        root = Path(__file__).resolve().parent / "runs/wikigen" / kind.removeprefix("wikigen-") / "data" / "train_data"
        tables = [pq.read_table(f) for f in sorted(root.glob("train-*.parquet"))[: int(n)]]
        self.texts = pa.chunked_array([chunk for t in tables for col in t.columns for chunk in col.chunks])

    def __getitem__(self, i):
        if len(self.fields) == 1:
            return super().__getitem__(i)
        from platonic.data import qa_prompt

        return self.texts[i].as_py(), qa_prompt(self.questions[i].as_py()), self.answers[i].as_py()


prh_data.Captions = Captions


class PairedCaptions(prh_data.PairedCaptions):
    """``--features`` data, and ``qa:<table>``: each question with the precomputed embedding of its text."""

    def __init__(self, spec, features):
        if not spec.startswith("qa:"):
            return super().__init__(spec, features)
        import pyarrow.parquet as pq
        import torch

        t = pq.read_table(Path(__file__).resolve().parent / spec[3:], columns=["text", "question", "answer", "text_id"])
        self.texts, self.questions, self.answers = t["text"], t["question"], t["answer"]
        self.ids = t["text_id"].to_numpy()
        self.x = torch.load(features, map_location="cpu", mmap=True)
        assert len(self.x) > self.ids.max(), (features, len(self.x), self.ids.max())
        self.fields = ["caption", "question", "answer", "features"]

    def __len__(self):
        return len(self.texts) if hasattr(self, "fields") else super().__len__()

    def __getitem__(self, i):
        if not hasattr(self, "fields"):
            return super().__getitem__(i)
        from platonic.data import qa_prompt

        return self.texts[i].as_py(), qa_prompt(self.questions[i].as_py()), self.answers[i].as_py(), self.x[self.ids[i]].float()


prh_data.PairedCaptions = PairedCaptions


def lejepa(prh_train):
    """Patch prh-proof's train.py: ``platonic.lejepa.LeJEPA``, ``--projector mlp|none`` and ``--pretrained [name]``."""
    import stable_pretraining as spt
    import torch
    from platonic.lejepa import LeJEPA

    parse_args, build_networks = prh_train.parse_args, prh_train.build_networks

    def parse(argv=None):
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument("--projector", choices=["mlp", "none"], default="mlp")
        p.add_argument("--pretrained", nargs="?", const="google", default=None)  # flag alone: bert-{arch}-uncased
        extra, rest = p.parse_known_args(argv)
        return argparse.Namespace(**vars(parse_args(rest)), **vars(extra))

    def networks(args, tok):
        nets, fwd, dim = build_networks(args, tok)
        if args.projector == "none" and "model" in nets:
            nets["model"].projector = torch.nn.Identity()
        if args.pretrained and "model" in nets:
            name = f"bert-{args.arch}-uncased" if args.pretrained == "google" else args.pretrained
            bert = spt.backbone.utils.from_huggingface(name, pretrained=True).float()  # gte-base is stored in fp16
            bert.pooler = None  # as prh.models.TextEncoder
            nets["model"].backbone.bert = bert
        return nets, fwd, dim

    prh_train.LeJEPA, prh_train.parse_args, prh_train.build_networks = LeJEPA, parse, networks


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("prh_train", platonic.PRH_PROOF / "train.py")
    prh_train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prh_train)
    lejepa(prh_train)
    prh_train.main()
