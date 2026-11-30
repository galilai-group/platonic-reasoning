"""Zero-pair text pool of a domain: each corpus text with its Platonic views (a ``captions`` list column).

python -m scripts.views_textpool <text domain> <wikigen name> <out domain>
    e.g. remote_sensing remote_sensing-pvs-imaginex4 remote_sensing-views   # -> data/domains/<out>/text.parquet
"""

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

if __name__ == "__main__":
    src, name, out = sys.argv[1:4]
    text = pd.read_parquet(f"data/domains/{src}/text.parquet").text.tolist()
    blocks = sorted(Path(f"runs/wikigen/{name}/data/train_data").glob("*.parquet"))
    views = pd.concat([pq.read_table(f).to_pandas() for f in blocks], ignore_index=True)
    assert len(views) == len(text), f"{len(views)} rewritten rows for {len(text)} texts"
    same = sum(a.strip() == str(b).strip() for a, b in zip(text, views.org_caption))
    assert same >= 0.99 * len(text), f"only {same} of {len(text)} rows are the same text"  # cleaning may touch a few
    cols = sorted(c for c in views if c.startswith("alt_gen"))
    items = [[t] + [v for v in row if isinstance(v, str) and v.strip()] for t, row in zip(text, views[cols].itertuples(index=False))]
    dest = Path(f"data/domains/{out}")
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"captions": items}).to_parquet(dest / "text.parquet", index=False)
    mean = sum(len(i) for i in items) / len(items)
    (dest / "README.md").write_text(
        f"# {out}: zero-pair text pool\n\nThe {len(items):,} texts of {src}, each with its Platonic views "
        f"(runs/wikigen/{name}: {len(cols)} rewrites; {mean:.2f} texts per item after dropping empty rewrites). "
        "domain.corpus embeds an item as the mean of its texts. Built by scripts/views_textpool.py.\n"
    )
    print(f"{out}: {len(items):,} items, {mean:.2f} texts each ({same:,} rows matched their source text)")
