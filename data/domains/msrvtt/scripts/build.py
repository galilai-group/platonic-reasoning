"""Build data/domains/msrvtt from the local MSR-VTT copy (videos/video<i>.mp4, annotations/MSRVTT_data.json).

    python -I build.py $MSRVTT data/domains/msrvtt

Splits follow Xu et al. (CVPR 2016) by video id; train is halved into A (captions) and B (videos).
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import decord
import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
ann = json.load(open(src / "annotations/MSRVTT_data.json"))
clips = pd.DataFrame(ann["videos"]).drop(columns="id").rename(columns={"video_id": "id"})
clips["n"] = clips.id.str[5:].astype(int)
clips = clips.sort_values("n").reset_index(drop=True)
assert clips.n.tolist() == list(range(10_000))
clips["split"] = np.select([clips.n <= 6512, clips.n <= 7009], ["train", "val"], "test")
for s in ("train", "val", "test"):  # the json marks every clip train: check the id split
    ids = (src / f"splits/collaborative-experts/{s}_list_full.txt").read_text().split()
    assert sorted(ids) == sorted(clips.id[clips.split == s]), s
clips["path"] = [str(src / f"videos/{i}.mp4") for i in clips.id]
sents = pd.DataFrame(ann["sentences"]).sort_values(["video_id", "sen_id"])
caps = sents.groupby("video_id").caption.agg(lambda c: [t.strip() for t in c])
clips["captions"] = clips.id.map(caps)


def meta(p):
    vr = decord.VideoReader(p, num_threads=1)
    return len(vr), vr.get_avg_fps(), *vr[0].shape[:2]


with ThreadPoolExecutor(16) as ex:
    clips[["frames", "fps", "height", "width"]] = list(ex.map(meta, clips.path))
clips[["height", "width"]] = clips[["height", "width"]].astype(int)
clips["seconds"] = clips.frames / clips.fps

train, val, test = (clips[clips.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
val = val.iloc[np.sort(np.random.default_rng(0).choice(len(val), 300, replace=False))].reset_index(drop=True)
perm = np.random.default_rng(0).permutation(len(train))
a, b = train.iloc[np.sort(perm[: len(train) // 2])], train.iloc[np.sort(perm[len(train) // 2 :])]
text = pd.DataFrame({"text": a.captions.explode()}).drop_duplicates().reset_index(drop=True)
out.mkdir(parents=True, exist_ok=True)
text.to_parquet(out / "text.parquet")
b[["path", "id"]].reset_index(drop=True).to_parquet(out / "images.parquet")
for name, d in (("test", test), ("val", val)):
    d[["path", "captions", "id"]].to_parquet(out / f"{name}.parquet")

url = lambda d: set(d.url)  # noqa: E731  (several MSR-VTT clips are segments of one YouTube video)
test_caps = set(test.captions.explode())
stats = {
    "clips": {"train": len(train), "val_official": int((clips.split == "val").sum()), "test": len(test)},
    "test": len(test), "val": len(val), "train_half_A": len(a), "train_half_B": len(b),
    "images": len(b), "text": len(text), "text_captions_before_dedup": int(a.captions.str.len().sum()),
    "captions_per_clip": sorted(set(clips.captions.str.len())),
    "test_references": int(test.captions.str.len().sum()),
    "id_overlap": {"A&B": len(set(a.id) & set(b.id)), "train&test": len(set(train.id) & set(test.id)),
                   "train&val": len(set(train.id) & set(val.id)), "val&test": len(set(val.id) & set(test.id))},
    "text_rows_equal_to_a_test_caption (generic sentences, kept)": int(text.text.isin(test_caps).sum()),
    "same_youtube_video_as_a_test_clip (the split is by source video)": {
        "A": int(a.url.isin(url(test)).sum()), "B": int(b.url.isin(url(test)).sum()),
        "val": int(val.url.isin(url(test)).sum())},
    "text_words_mean": round(float(text.text.str.split().str.len().mean()), 1),
    "seconds": clips.seconds.describe().round(2).to_dict(),
    "fps": {str(k): int(v) for k, v in clips.fps.round(2).value_counts().head(8).items()},
    "frame_size_hxw": {f"{h}x{w}": int(v) for (h, w), v in clips.groupby(["height", "width"]).size().items()},
}  # fmt: skip
json.dump(stats, open(out / "stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
