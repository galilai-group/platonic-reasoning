# cxr-rex: ReXGradient-160K report text (corpus only)

Text-only corpus for the chest X-ray domain (evaluation stays on `data/domains/cxr`: IU X-ray R2Gen test, RAD-DINO).
Source: Hugging Face `rajpurkarlab/ReXGradient-160K` (gated: requires accepting the dataset's terms on Hugging Face), only
`metadata/{train,valid,test}_metadata.csv` downloaded to `runs/domains_raw/cxr/rexgradient/` (no images).
`text.parquet`: the Findings section of every study with at least 5 words (any IU test findings text removed by exact
match), columns text, impression, study, split; shuffled with seed 0. License: ReXGradient non-commercial terms.

```bash
huggingface-cli download rajpurkarlab/ReXGradient-160K --repo-type dataset --include "metadata/*" --local-dir runs/domains_raw/cxr/rexgradient
python - <<'PY'
import pandas as pd
R = "runs/domains_raw/cxr/rexgradient/metadata"
m = pd.concat([pd.read_csv(f"{R}/{s}_metadata.csv").assign(split=s) for s in ("train", "valid", "test")], ignore_index=True)
m["text"] = m.Findings.fillna("").astype(str).str.strip()
iu = {str(c[0]).strip() for c in pd.read_parquet("data/domains/cxr/test.parquet").captions}  # build cxr first
d = m[(m.text.str.split().str.len() >= 5) & ~m.text.isin(iu)]
d = pd.DataFrame({"text": d.text, "impression": d.Impression, "study": d.StudyInstanceUid, "split": d.split})
d.sample(frac=1, random_state=0).reset_index(drop=True).to_parquet("data/domains/cxr-rex/text.parquet", index=False)
PY
```

