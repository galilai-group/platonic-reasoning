"""Build the IU X-ray (R2Gen split) parts of data/domains/cxr: text, images (pool B), val, test.

R2Gen image i.png of a study is its i-th Open-i file in sorted order; views come from `indiana_projections.csv`.
Usage: python -I build_iu.py RAW OUT
"""
import json, os, sys
import numpy as np, pandas as pd
from PIL import Image

RAW, OUT = sys.argv[1], sys.argv[2]
IMG = f"{RAW}/r2gen_iu/extracted/iu_xray/images"
ann = json.load(open(f"{RAW}/r2gen_iu/extracted/iu_xray/annotation.json"))
proj = pd.read_csv(f"{RAW}/iu_meta/indiana_projections.csv")  # uid, filename, projection
rep = pd.read_csv(f"{RAW}/iu_meta/indiana_reports_text.csv").set_index("uid")  # uid, findings, impression

views = {k: g.sort_values("filename").projection.tolist() for k, g in proj.groupby("uid")}  # one uid = one study


def key(sid):  # 'CXR1_1_IM-0001' -> 1 (the Open-i report uid)
    return int(sid[3:].split("_")[0])


def sym(path):  # left-right mirror correlation of a 64x64 thumbnail, and its pixel std
    x = np.asarray(Image.open(path).convert("L").resize((64, 64)), dtype=np.float32)
    return float(np.corrcoef(x.ravel(), x[:, ::-1].ravel())[0, 1]), float(x.std())


# studies whose image count differs from Open-i: views set by eye, blank extras marked "Junk"
MANUAL = {"CXR2084_IM-0715-1001": ["Frontal", "Junk", "Junk", "Lateral"],
          "CXR2560_IM-1064": ["Frontal", "Lateral", "Frontal", "Junk"],
          "CXR3809_IM-1919": ["Frontal", "Junk", "Lateral"]}


rows, agree, checked = [], 0, 0
for split, recs in ann.items():
    for r in recs:
        sid = r["id"]
        n = len([p for p in os.listdir(f"{IMG}/{sid}") if p.endswith(".png")])
        v = MANUAL.get(sid, views.get(key(sid), []))
        ok = len(v) == n
        s = [sym(f"{IMG}/{sid}/{i}.png") for i in range(n)]
        if ok and sorted(v[:2]) == ["Frontal", "Lateral"]:
            checked += 1
            agree += (s[0][0] > s[1][0]) == (v[0] == "Frontal")
        for i in range(n):
            rows.append(dict(split=split, study_id=sid, path=f"{IMG}/{sid}/{i}.png", idx=i, symmetry=s[i][0],
                             pixel_std=s[i][1], view=(v[i] if ok else "unknown"), report=r["report"]))
df = pd.DataFrame(rows)
print(f"symmetry agrees with projection tag on {agree}/{checked} F/L pairs")
print("view tags:", df.view.value_counts().to_dict())
assert (df.view != "unknown").all()
print("near-blank images (64px std < 8):", df[df.pixel_std < 8][["study_id", "idx", "view"]].values.tolist())
df["frontal"] = df.view == "Frontal"
df["impression"] = [rep.impression.get(key(s)) for s in df.study_id]
df.to_csv(f"{RAW}/iu_meta/iu_r2gen_images_views.csv", index=False)

# halves A (text) and B (images) of R2Gen train, by study, seed 0
train = sorted(r["id"] for r in ann["train"])
perm = np.random.default_rng(0).permutation(len(train))
A = {train[i] for i in perm[: len(train) // 2]}
B = set(train) - A
st = df.drop_duplicates("study_id").set_index("study_id")

text = st.loc[sorted(A), ["report", "impression"]].reset_index().rename(columns={"report": "text"})
text["source"] = "iu_xray_r2gen_trainA"
text[["text", "impression", "study_id", "source"]].to_parquet(f"{OUT}/text.parquet", index=False)

pool = df[df.study_id.isin(B) & df.frontal][["path", "study_id"]].assign(source="iu_xray_r2gen_trainB")
pool.to_parquet(f"{RAW}/iu_meta/images_iu.parquet", index=False)  # merged with NIH by build_pool.py


def paired(split):  # first frontal image per study
    d = df[(df.split == split) & df.frontal].sort_values(["study_id", "idx"]).drop_duplicates("study_id")
    print(split, "lateral-only studies dropped:", sorted({r["id"] for r in ann[split]} - set(d.study_id)))
    return pd.DataFrame(dict(path=d.path.values, captions=[[t] for t in d.report], impression=d.impression.values,
                             study_id=d.study_id.values))


for split, name in [("test", "test"), ("val", "val")]:
    p = paired(split)
    p.to_parquet(f"{OUT}/{name}.parquet", index=False)
    print(name, len(p), "studies,", int(p.impression.isna().sum()), "without impression")
print("text", len(text), "pool B frontal images", len(pool), "studies A/B", len(A), len(B),
      "missing impression (text/test/val)", int(text.impression.isna().sum()))
assert not (A & B) and not (set(train) & {r["id"] for r in ann["test"] + ann["val"]})
