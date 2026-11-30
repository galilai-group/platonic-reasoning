# wiki-photos: imagined photographs of Wikipedia sentences (text-only corpus)

The two photographs (`alt_gen0`, `alt_gen1`) that the text-only LLM (Qwen2.5-7B-Instruct, prompt `wiki-imagine`)
imagined for the sentences of `runs/wikigen/wiki-imagine2` blocks 0-9 (2.5M sentences, written by
`scripts/slurm/wiki10m_launch.sh imagine2`, already cleaned by `platonic/generate.py wikicombine`), deduplicated, 2M
drawn with seed 0, cut to their first sentence (kept if 5-30 words) and deduplicated again: caption-style English text,
the text corpus of the photo domain (`coco-karpathy/text.parquet` is its first 200,000 sentences). No image, caption or
pair is involved in writing it.

```bash
python - <<'PY'
import re, numpy as np, pandas as pd, pyarrow.parquet as pq
cols = [pq.read_table(f"runs/wikigen/wiki-imagine2/data/train_data/train-{i:05d}.parquet", columns=["alt_gen0", "alt_gen1"]) for i in range(10)]
texts = list(dict.fromkeys(x for t in cols for c in ("alt_gen0", "alt_gen1") for x in t[c].to_pylist() if x))
texts = [texts[i] for i in np.random.default_rng(0).choice(len(texts), 2_000_000, replace=False)]
first = (re.split(r"(?<=[.!?])\s+", x.strip(), maxsplit=1)[0] for x in texts)
out = list(dict.fromkeys(x for x in first if 5 <= len(x.split()) <= 30))
pd.DataFrame({"text": out}).to_parquet("data/domains/wiki-photos/text.parquet", index=False)
PY
```
