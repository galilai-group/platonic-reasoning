"""Build data/domains/chebi from the ChEBI-20 release of MolT5 (train/validation/test.txt: CID, SMILES, description).

    python -I build.py <dir with the three .txt files> <out dir>

Train is halved into A (descriptions) and B (canonical SMILES); rows equal to a test or val item are removed.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
src, out = Path(sys.argv[1]), Path(sys.argv[2])


def read(split):
    d = pd.read_csv(src / f"{split}.txt", sep="\t", quoting=csv.QUOTE_NONE, dtype={"CID": str})
    d = d.rename(columns={"CID": "cid", "SMILES": "smiles_orig", "description": "text"})
    mols = [Chem.MolFromSmiles(s) for s in d.smiles_orig]
    d["path"] = [Chem.MolToSmiles(m) for m in mols]
    d["inchikey"] = [Chem.MolToInchiKey(m) for m in mols]
    d["text"] = d.text.str.split().str.join(" ")
    return d.sort_values("cid", key=lambda c: c.astype(int)).reset_index(drop=True)


train, val, test = read("train"), read("validation"), read("test")
val = val.iloc[np.sort(np.random.default_rng(0).choice(len(val), 300, replace=False))].reset_index(drop=True)
perm = np.random.default_rng(0).permutation(len(train))
a, b = train.iloc[perm[: len(train) // 2]], train.iloc[perm[len(train) // 2 :]]
held_text, held_mol = set(test.text) | set(val.text), set(test.path) | set(val.path)
text = a[~a.text.isin(held_text)][["text", "cid"]].reset_index(drop=True)
pool = b[~b.path.isin(held_mol)][["path", "cid"]].reset_index(drop=True)
out.mkdir(parents=True, exist_ok=True)
text.to_parquet(out / "text.parquet")
pool.to_parquet(out / "images.parquet")
for name, d in (("test", test), ("val", val)):
    d.assign(captions=[[t] for t in d.text])[["path", "captions", "cid", "smiles_orig"]].to_parquet(out / f"{name}.parquet")

skeleton = lambda d: set(d.inchikey.str[:14])  # noqa: E731  (InChIKey first block: same skeleton, any stereo)
stats = {
    "text": len(text), "images": len(pool), "test": len(test), "val": len(val),
    "train_half_A": len(a), "train_half_B": len(b),
    "removed_text_equal_to_test_or_val": int(a.text.isin(held_text).sum()),
    "removed_pool_equal_to_test_or_val": int(b.path.isin(held_mol).sum()),
    "cid_overlap": {"A&B": len(set(a.cid) & set(b.cid)), "train&test": len(set(train.cid) & set(test.cid)),
                    "train&val": len(set(train.cid) & set(val.cid)), "val&test": len(set(val.cid) & set(test.cid))},
    "skeleton_overlap_with_test (stereoisomers, not removed)": {"text_A": len(skeleton(a) & skeleton(test)),
                                                               "pool_B": len(skeleton(b) & skeleton(test))},
    "text_words_mean": round(float(text.text.str.split().str.len().mean()), 1),
    "smiles_chars_mean": round(float(pool.path.str.len().mean()), 1),
}  # fmt: skip
(out / "stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
