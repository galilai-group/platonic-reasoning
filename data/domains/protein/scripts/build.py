"""Build data/domains/protein from Prot2Text-Data (habdine/Prot2Text-Data: train/validation/test parquet files).

    python -I build.py <dir with the three parquet files> <out dir>

Train proteins are halved into A (descriptions) and B (sequences) by groups sharing an entry-name mnemonic or a
description. A descriptions equal to a test or val one go to text_shared.parquet.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

src, out = Path(sys.argv[1]), Path(sys.argv[2])


def read(split):
    d = pd.read_parquet(src / f"{split}-00000-of-00001.parquet").rename(columns={"sequence": "path"})
    d["text"] = d.function.str.split().str.join(" ")
    d["fam"] = d.name.str.split("_").str[0]  # entry-name mnemonic, shared by orthologs
    return d.sort_values("accession").reset_index(drop=True)


train, val, test = read("train"), read("validation"), read("test")
val = val.iloc[np.sort(np.random.default_rng(0).choice(len(val), 300, replace=False))].reset_index(drop=True)

# groups: connected components of the protein-{mnemonic, description} graph
n, fam, fun = len(train), pd.factorize(train.fam)[0], pd.factorize(train.text)[0]
edges = np.r_[n + fam, n + fam.max() + 1 + fun]
graph = coo_matrix((np.ones(2 * n), (np.r_[np.arange(n), np.arange(n)], edges)), shape=(edges.max() + 1,) * 2)
group = connected_components(graph, directed=False)[1][:n]
group = pd.factorize(group)[0]
size, in_a, filled = np.bincount(group), np.zeros(group.max() + 1, bool), 0
for g in np.random.default_rng(0).permutation(len(size)):
    if filled + size[g] <= n // 2:
        in_a[g], filled = True, filled + size[g]
a, b = train[in_a[group]], train[~in_a[group]]

held_text, held_seq = set(test.text) | set(val.text), set(test.path) | set(val.path)
text = a.groupby("text", sort=True).size().rename("n_proteins").reset_index()
shared = text.text.isin(held_text)
pool = b[~b.path.isin(held_seq)][["path", "accession"]].reset_index(drop=True)
out.mkdir(parents=True, exist_ok=True)
text[~shared].reset_index(drop=True).to_parquet(out / "text.parquet")
text[shared].reset_index(drop=True).to_parquet(out / "text_shared.parquet")
pool.to_parquet(out / "images.parquet")
for name, d in (("test", test), ("val", val)):
    d.assign(captions=[[t] for t in d.text])[["path", "captions", "accession", "name"]].to_parquet(out / f"{name}.parquet")

length = lambda d: {"median": int(d.path.str.len().median()), "max": int(d.path.str.len().max()), "over_1022": int((d.path.str.len() > 1022).sum())}  # noqa: E731
stats = {
    "text": int((~shared).sum()), "text_shared": int(shared.sum()), "images": len(pool), "test": len(test), "val": len(val),
    "train": n, "train_half_A": len(a), "train_half_B": len(b), "groups": len(size), "largest_group": int(size.max()),
    "removed_pool_equal_to_test_or_val": int(b.path.isin(held_seq).sum()),
    "accession_overlap": {"A&B": len(set(a.accession) & set(b.accession)),
                          "train&test": len(set(train.accession) & set(test.accession)),
                          "train&val": len(set(train.accession) & set(val.accession)),
                          "val&test": len(set(val.accession) & set(test.accession))},
    "description_overlap_A&B": len(set(a.text) & set(b.text)), "mnemonic_overlap_A&B": len(set(a.fam) & set(b.fam)),
    "test_rows_whose_description_is_in": {"train": int(test.text.isin(set(train.text)).sum()),
                                          "half_A (moved to text_shared)": int(test.text.isin(set(a.text)).sum()),
                                          "half_B (hidden, no text)": int(test.text.isin(set(b.text)).sum())},
    "test_rows_whose_mnemonic_is_in": {"half_A": int(test.fam.isin(set(a.fam)).sum()),
                                       "half_B": int(test.fam.isin(set(b.fam)).sum())},
    "text_words_mean": round(float(text[~shared].text.str.split().str.len().mean()), 1),
    "test_caption_words_mean": round(float(test.text.str.split().str.len().mean()), 1),
    "length": {"images": length(pool), "test": length(test), "val": length(val)},
}  # fmt: skip
(out / "stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
