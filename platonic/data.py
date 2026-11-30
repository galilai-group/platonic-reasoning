"""Training texts with discovered positives, as a dataset for ``prh-proof``'s ``train.py`` (``--data lists:<file>``)."""

import torch
from transformers import AutoTokenizer

from prh import data as prh_data
from prh.models import TOKENIZER


class Lists(torch.utils.data.Dataset):
    """Texts and their positive lists: each view of item ``i`` draws a text from list ``i`` (its own text first).

    ``path``: a ``torch.save``'d dict of ``texts`` and ``lists``; a fraction ``q`` of items gets its whole list."""

    def __init__(self, path, q=1.0):
        import pyarrow as pa

        d = torch.load(path, weights_only=False)
        self.texts, self.lists, self.q, self.tok = pa.array(d["texts"]), d["lists"], q, None

    def __len__(self):
        return len(self.lists)

    def __getitem__(self, i):
        self.tok = self.tok or AutoTokenizer.from_pretrained(TOKENIZER)
        own = self.lists[i] if self.q and torch.rand(()).item() < self.q else self.lists[i][:1]
        ids = prh_data._tokenize(self.tok, [self.texts[j].as_py() for j in own])
        return (ids if len(own) > 1 else ids[0]), -1, False


def qa_prompt(question):
    """Prompt the question-answering decoder reads after its soft prompt."""
    return f"Question: {question.strip()} Answer:"
