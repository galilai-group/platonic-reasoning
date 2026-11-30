"""Build the ``insectfrog`` domain: non-bird animal sounds (insects, frogs, mammals, reptiles) and their species.

    python -I data/domains/insectfrog/scripts/build.py meta     # iNat API: insect names/taxonomy, observation coordinates
    python -I data/domains/insectfrog/scripts/build.py plan     # metadata only: roles, species, manifest.parquet
    python -I data/domains/insectfrog/scripts/build.py fetch    # iNatSounds members (streamed) + InsectSet459 source files
    python -I data/domains/insectfrog/scripts/build.py write    # 16 kHz mono clips + the parquets
    python -I data/domains/insectfrog/scripts/build.py check    # -> stats.json

Sources are iNatSounds (frogs, mammals, reptiles) and InsectSet459 (insects). Splits follow ``bioacoustics``: one role
per recordist across sources, val/test away from train/pool sites, short and duplicated recordings dropped.
"""

import importlib.util
import json
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("biobuild", ROOT / "data/domains/bioacoustics/scripts/build.py")
bio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bio)

RAW, OUT, TRAIN = ROOT / "runs/domains_raw/insectfrog", ROOT / "data/domains/insectfrog", ROOT / "data/domains/insectfrog-train"
INAT = ROOT / "runs/domains_raw/bioacoustics"  # shared iNatSounds annotations
IS459 = RAW / "insectset459/InsectSet459_Train_Val_Test_Annotation.csv"
ROLES = {"text": 0.10, "pool": 0.28, "train": 0.27, "test": 0.27, "val": 0.08}  # share of recordists per role
MIN = {"test": 10, "val": 2, "train": 12, "pool": 15, "text": 3}  # per species and role, to keep a species
MAX = {"test": 20, "val": 3, "train": 30, "pool": 50, "text": 300}  # per species and role
CAP = {"test": 2, "val": 1, "train": 3, "pool": 5, "text": 10**6}  # per (recordist, species) and role
SPARE = 1.3  # extra InsectSet459 rows planned, since durations are unknown and links may be dead
SPECIES, MIN_DUR, CELL = 150, 3.0, 0.01
API = "https://api.inaturalist.org/v1"


def who(s):
    """Normalised recordist name, the role key across sources."""
    return " ".join(unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().split())


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "platonic-reasoning research"}), timeout=60) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001  (rate limit, transient)
            time.sleep(5 * (t + 1))
    raise RuntimeError(url)


def meta():
    """Fetch iNat taxa of the InsectSet459 species and coordinates of their observations."""
    s = pd.read_csv(IS459)
    taxa = {}
    for name in sorted(s.species_name.str.replace("_", " ").unique()):
        r = [t for t in get(f"{API}/taxa?q={urllib.parse.quote(name)}&rank=species&per_page=10&locale=en")["results"] if t["name"] == name]
        taxa[name] = r[0]["id"] if r else None
        time.sleep(1.1)
    ids, full = [i for i in taxa.values() if i], {}
    for i in range(0, len(ids), 30):
        for t in get(f"{API}/taxa/{','.join(map(str, ids[i : i + 30]))}?locale=en")["results"]:
            rank = {a["rank"]: a["name"] for a in t.get("ancestors", [])}
            full[t["id"]] = {"common": t.get("preferred_common_name") or "", "genus": rank.get("genus", ""), "family": rank.get("family", ""),
                             "order": rank.get("order", ""), "class": rank.get("class", ""), "inat_name": t["name"]}  # fmt: skip
        time.sleep(1.1)
    rows = [{"scientific": n, "taxon_id": i} | full.get(i, {}) for n, i in taxa.items()]
    pd.DataFrame(rows).to_csv(RAW / "insectset459/taxa.csv", index=False)
    obs = s.observation[s.observation.str.contains("inaturalist")].str.extract(r"observations/(\d+)")[0].astype(int).unique()
    got = []
    for i in range(0, len(obs), 200):
        for o in get(f"{API}/observations?id={','.join(map(str, obs[i : i + 200]))}&per_page=200")["results"]:
            lat, lon = (o.get("geojson") or {}).get("coordinates", [None, None])[::-1] if o.get("geojson") else (None, None)
            got.append({"obs": o["id"], "latitude": lat, "longitude": lon, "user": (o.get("user") or {}).get("name") or (o.get("user") or {}).get("login")})
        time.sleep(1.1)
    pd.DataFrame(got).to_parquet(RAW / "insectset459/observations.parquet")
    print(len(rows), "taxa,", sum(bool(r.get("common")) for r in rows), "with an English name;", len(got), "of", len(obs), "observations")


def metadata():
    """Candidate recordings of both sources, one schema."""
    m = bio.metadata()
    m = m[m["class"].isin(["Amphibia", "Mammalia", "Reptilia"])]
    a = m.assign(source="inat", key="inat:" + m.id.astype(str), recordist=m.rights_holder, url="")
    s = pd.read_csv(IS459)
    s["scientific"] = s.species_name.str.replace("_", " ")
    tax = pd.read_csv(RAW / "insectset459/taxa.csv").fillna("")
    s = s.merge(tax.drop(columns=["taxon_id"]), on="scientific", how="left")
    s["obs"] = s.observation.str.extract(r"inaturalist.org/observations/(\d+)")[0].astype(float)
    s = s.merge(pd.read_parquet(RAW / "insectset459/observations.parquet")[["obs", "latitude", "longitude"]], on="obs", how="left")
    s["class"] = "Insecta"
    s = s[s.background.isna()]  # no other species audible
    b = s.assign(source="is459", key="is459:" + s.file_name, recordist=s.contributor, url=s.file, duration=np.nan,
                 file_name=s.file_name, archive="", id=-1)  # fmt: skip
    cols = ["key", "source", "id", "file_name", "archive", "url", "recordist", "latitude", "longitude", "duration",
            "scientific", "common", "class", "order", "family", "genus"]  # fmt: skip
    u = pd.concat([a[cols], b[cols]], ignore_index=True)
    u = u[(u.common.fillna("") != "") & ~(u.duration < MIN_DUR)]  # English-named, >= 3 s when known
    return u.assign(who=u.recordist.map(who))


def plan():
    u = metadata()
    people = np.array(sorted(u.who.unique()))
    role = dict(zip(people, np.random.default_rng(0).choice(list(ROLES), len(people), p=list(ROLES.values()))))
    u["role"] = u.who.map(role)
    geo = u.latitude.notna()
    u["cell"] = ""
    u.loc[geo, "cell"] = np.floor(u.latitude[geo] / CELL).astype(int).astype(str) + "_" + np.floor(u.longitude[geo] / CELL).astype(int).astype(str)
    seen = set(u[u.role.isin(["train", "pool"]) & geo].cell)
    near = u.role.isin(["val", "test"]) & geo & u.cell.isin(seen)
    print(f"val/test candidates in a ~1 km cell with train/pool audio: {near.sum()} of {u.role.isin(['val', 'test']).sum()} (dropped)")
    u = u[~near].rename(columns={"who": "who_key"})
    u["rights_holder"] = u.who_key  # the key of bio.capped
    pick = {r: bio.capped(u[u.role == r], CAP[r], 0) for r in ROLES}
    c = pd.DataFrame({r: d.groupby("scientific").size() for r, d in pick.items()}).fillna(0).astype(int)
    ok = pd.Series(np.all([c[r] >= q for r, q in MIN.items()], 0), c.index)
    total = u.groupby("scientific").size()
    keep = total[ok.reindex(total.index, fill_value=False)].sort_values(ascending=False, kind="stable").index[:SPECIES]
    print(f"species meeting every minimum: {ok.sum()}; kept {len(keep)}")
    out = []
    for r, d in pick.items():
        d = d[d.scientific.isin(keep)]
        spare = d.source.eq("is459") & (r != "text")
        n = d.groupby("scientific").cumcount()
        out.append(d[(n < MAX[r]) | (spare & (n < np.ceil(MAX[r] * SPARE)))])
    m = pd.concat(out, ignore_index=True)
    m["order_in_role"] = m.groupby(["role", "scientific"]).cumcount()
    m["clip"] = [str(RAW / f"clips/{i:05d}.wav") for i in range(len(m))]
    m.loc[m.role == "text", "clip"] = ""
    m.to_parquet(RAW / "manifest.parquet")
    print(m.groupby(["role", "class"]).size().unstack(0), m.groupby(["role", "source"]).size().unstack(0), sep="\n")
    print("recordists per role:", m.groupby("role").who_key.nunique().to_dict())
    for a in ("train", "val", "test"):
        (RAW / f"members-{a}.txt").write_text("".join(f + "\n" for f in sorted(m[(m.role != "text") & (m.archive == a)].file_name)))


def fetch():
    """Download the planned iNatSounds and InsectSet459 audio."""
    m = pd.read_parquet(RAW / "manifest.parquet")
    (RAW / "inat/audio").mkdir(parents=True, exist_ok=True)
    (RAW / "is459/audio").mkdir(parents=True, exist_ok=True)

    def tar(a):
        cmd = f"curl -sS --retry 5 {bio.URL.format(a)} | tar -xz -C {RAW / 'inat/audio'} --files-from {RAW / f'members-{a}.txt'}"
        return a, subprocess.run(["bash", "-o", "pipefail", "-c", cmd]).returncode

    def dl(row):
        dst = RAW / "is459/audio" / row.file_name
        if not dst.exists():
            for t in range(4):
                try:
                    req = urllib.request.Request(row.url, headers={"User-Agent": "platonic-reasoning research"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    dst.with_suffix(".part").write_bytes(data)
                    dst.with_suffix(".part").rename(dst)
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(3 * (t + 1))
        return dst.exists()

    rows = list(m[(m.role != "text") & (m.source == "is459")].itertuples())
    with ThreadPoolExecutor(3) as tx, ThreadPoolExecutor(12) as dx:
        jobs = [tx.submit(tar, a) for a in ("train", "val", "test") if (RAW / f"members-{a}.txt").read_text()]
        ok = list(dx.map(dl, rows))
        print("InsectSet459 files:", sum(ok), "of", len(ok), flush=True)
        print([j.result() for j in jobs])


def decode(src, dst, clip=20.0, rate=16_000):
    """Write the first ``clip`` s of an audio file as mono 16-bit WAV; return (source rate, seconds)."""
    import av
    import torch
    import torchaudio
    from scipy.io import wavfile

    with av.open(str(src)) as f:
        st = f.streams.audio[0]
        r, chunks = st.rate, []
        for fr in f.decode(st):
            x = fr.to_ndarray().astype(np.float32)
            if fr.format.name in ("s16", "s16p"):
                x /= 32768.0
            elif fr.format.name in ("s32", "s32p"):
                x /= 2.0**31
            chunks.append(x.reshape(-1, len(fr.layout.channels)).T if not fr.format.is_planar else x)
            if sum(c.shape[1] for c in chunks) >= clip * r:
                break
    w = torch.from_numpy(np.concatenate(chunks, 1)).mean(0)[: int(clip * r)]
    w = torchaudio.functional.resample(w, r, rate)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(dst, rate, (w.clamp(-1, 1) * 32767).round().short().numpy())
    return r, len(w) / rate


GROUP = {"Anura": "frog", "Caudata": "salamander", "Orthoptera": "orthopteran", "Hemiptera": "cicada"}
FAMILY = {"Bufonidae": "toad", "Gryllidae": "cricket", "Oecanthidae": "tree cricket", "Gryllotalpidae": "mole cricket",
          "Tettigoniidae": "katydid", "Acrididae": "grasshopper", "Trigonidiidae": "cricket", "Mogoplistidae": "cricket",
          "Cicadidae": "cicada"}  # fmt: skip


def noun(row):
    """The animal's kind, by family, order or class."""
    return FAMILY.get(row["family"]) or GROUP.get(row["order"]) or {"Mammalia": "mammal", "Reptilia": "reptile"}.get(row["class"], "animal")


def caption(row, k):
    """Caption template ``k`` (0-3) of a recording."""
    g, name, sci, an = noun(row), row["common"], row["scientific"], bio.an
    return [f"The sound of {an(name)} ({sci}).",
            f"{an(name)[0].upper()}{an(name)[1:]}, {sci}, calling: {an(g)} of the family {row['family']}.",
            f"Recording of {sci}, the {name}.",
            f"{an(g)[0].upper()}{an(g)[1:]} calling: {name} ({sci}, order {row['order']}, family {row['family']})."][k]  # fmt: skip


def write():
    import hashlib

    m = pd.read_parquet(RAW / "manifest.parquet")
    if "planned_role" in m:  # a re-run starts from the plan
        m["role"] = m.planned_role
    m["planned_role"] = m.role
    audio = m[m.role != "text"]
    src = [RAW / "inat/audio" / f if s == "inat" else RAW / "is459/audio" / f for s, f in zip(audio.source, audio.file_name)]

    def one(a):
        try:
            if not Path(a[0]).exists():
                return None, None, ""
            r, sec = decode(a[0], a[1])
            return r, sec, hashlib.md5(open(a[0], "rb").read()).hexdigest()
        except Exception:  # noqa: BLE001  (undecodable file)
            return None, None, ""

    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(one, zip(src, audio["clip"])))
    m.loc[audio.index, "rate"] = [r for r, _, _ in res]
    m.loc[audio.index, "seconds"] = [s for _, s, _ in res]
    m.loc[audio.index, "md5"] = [h for _, _, h in res]
    a = m.loc[audio.index]
    bad = a.seconds.isna() | (a.seconds < MIN_DUR - 1e-3)
    dup = (a.md5 != "") & ((a.scientific.groupby(a.md5).transform("nunique") > 1) | a.md5.duplicated())
    m.loc[a.index[bad], "role"] = "bad"
    m.loc[a.index[dup & ~bad], "role"] = "dup"
    a = m[m.role.isin(list(MAX)) & (m.role != "text")].sort_values(["role", "scientific", "order_in_role"])
    over = a.groupby(["role", "scientific"]).cumcount() >= a.role.map(MAX)  # spares beyond MAX
    m.loc[a.index[over], "role"] = "spare"
    m.to_parquet(RAW / "manifest.parquet")
    print("dropped:", m[m.role != m.planned_role].groupby(["planned_role", "role"]).size().to_dict())
    keep = m[m.role.isin(list(MAX))]
    audio = keep[keep.role != "text"]
    caps = lambda d: [[caption(r, k) for k in range(4)] for r in d.to_dict("records")]  # noqa: E731
    cols = ["path", "captions", "species", "scientific", "class", "order", "family", "source", "rights_holder"]
    out = lambda d: d.assign(path=d["clip"], captions=caps(d), species=d.common, rights_holder=d.recordist)[cols].reset_index(drop=True)  # noqa: E731
    text = keep[keep.role == "text"]
    k = np.random.default_rng(0).integers(0, 4, len(text))
    OUT.mkdir(parents=True, exist_ok=True)
    TRAIN.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": [caption(r, i) for r, i in zip(text.to_dict("records"), k)], "species": text.common.to_numpy()}).to_parquet(OUT / "text.parquet")
    audio[audio.role == "pool"][["clip", "key"]].rename(columns={"clip": "path"}).reset_index(drop=True).to_parquet(OUT / "images.parquet")
    for role, d in (("val", OUT / "val.parquet"), ("test", OUT / "test.parquet"), ("train", TRAIN / "val.parquet")):
        out(audio[audio.role == role].sample(frac=1, random_state=0)).to_parquet(d)
    tax = keep.drop_duplicates("scientific").sort_values(["class", "order", "family", "scientific"])
    tax[["common", "scientific", "class", "order", "family", "genus"]].to_csv(OUT / "species.csv", index=False)
    print(audio.groupby(["role", "class"]).size().unstack(0), audio.groupby("role").seconds.describe(), sep="\n")


def check():
    """Check clips and role disjointness; write ``stats.json``."""
    import hashlib

    from scipy.io import wavfile

    m = pd.read_parquet(RAW / "manifest.parquet")
    st = {"dropped": m[m.role != m.planned_role].groupby("role").size().to_dict()}
    m = m[m.role.isin(list(ROLES))]
    tabs = {"text": pd.read_parquet(OUT / "text.parquet"), "pool": pd.read_parquet(OUT / "images.parquet"),
            "val": pd.read_parquet(OUT / "val.parquet"), "test": pd.read_parquet(OUT / "test.parquet"),
            "train": pd.read_parquet(TRAIN / "val.parquet")}  # fmt: skip
    audio = m[m.role != "text"].set_index("clip")
    paths = [p for r in ("pool", "val", "test", "train") for p in tabs[r].path]
    assert set(paths) == set(audio.index) and len(paths) == len(set(paths))

    def read(p):
        r, w = wavfile.read(p)
        return r, w.ndim, str(w.dtype), len(w) / r, bool(np.abs(w).max() > 0), hashlib.md5(w.tobytes()).hexdigest()

    with ThreadPoolExecutor(32) as ex:
        res = pd.DataFrame(list(ex.map(read, paths)), columns=["rate", "ndim", "dtype", "seconds", "nonzero", "md5"], index=paths)
    res["role"] = audio.loc[paths, "role"].to_numpy()
    st |= {"rows": {r: len(t) for r, t in tabs.items()}, "format": {str(k): v for k, v in res.groupby(["rate", "ndim", "dtype"]).size().items()},
           "seconds": res.seconds.describe().round(3).to_dict(), "silent": int((~res.nonzero).sum())}  # fmt: skip
    for col, d in (("md5", res), ("src_md5", audio.loc[paths].rename(columns={"md5": "src_md5"}).assign(role=res.role.to_numpy()))):
        g = d.groupby(col).role.agg(lambda r: len(set(r)))
        st[f"{col}_shared_across_roles"], st[f"{col}_duplicate_files"] = int((g > 1).sum()), int(d[col].duplicated().sum())
    people = m.groupby("role").who_key.agg(set)
    st["recordists"] = {r: len(s) for r, s in people.items()}
    st["recordists_shared"] = {f"{a}&{b}": len(people[a] & people[b]) for i, a in enumerate(people.index) for b in people.index[i + 1 :]}
    st["recordings_shared"] = int(m.key.duplicated().sum())
    sp = {r: set(t.species) for r, t in tabs.items() if "species" in t} | {"pool": set(m[m.role == "pool"].common)}
    st["species"] = {r: len(s) for r, s in sp.items()}
    assert all(s == sp["test"] for s in sp.values())
    st["per_species"] = {r: m[m.role == r].groupby("common").size().describe().round(2).to_dict() for r in ROLES}
    st["by_class"] = {r: m[m.role == r].drop_duplicates("common")["class"].value_counts().to_dict() for r in ("test",)}
    st["by_class_rows"] = {r: m[m.role == r]["class"].value_counts().to_dict() for r in ("val", "test", "train", "pool")}
    st["source_rows"] = {r: m[m.role == r].source.value_counts().to_dict() for r in ROLES}
    st["with_coordinates"] = {r: float(m[m.role == r].latitude.notna().mean()) for r in ROLES}

    def km(a, b):
        la, lo = (np.radians(a[c].to_numpy(float))[:, None] for c in ("latitude", "longitude"))
        lb, lob = (np.radians(b[c].to_numpy(float))[None] for c in ("latitude", "longitude"))
        h = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((lob - lo) / 2) ** 2
        return 6371 * 2 * np.arcsin(np.sqrt(h))

    g = m[m.latitude.notna()]
    fitpool, train = g[g.role.isin(["train", "pool"])], g[g.role == "train"]
    for r in ("val", "test"):
        e = g[g.role == r]
        any_ = km(e, fitpool).min(1)
        same = pd.concat([pd.Series(km(x, train[train.common == s]).min(1) if (train.common == s).any() else np.inf, x.index) for s, x in e.groupby("common")])
        st[f"{r}_km_to_nearest_train_or_pool"] = {"n": len(e), "min": float(any_.min()), "median": float(np.median(any_)), "under_5km": int((any_ < 5).sum())}
        st[f"{r}_km_to_nearest_train_same_species"] = {"min": float(same.min()), "median": float(np.median(same)), "under_5km": int((same < 5).sum())}
    t = tabs["text"].text
    st["text"] = {"rows": len(t), "distinct": int(t.nunique()), "words_mean": float(t.str.split().map(len).mean())}
    json.dump(st, open(OUT / "stats.json", "w"), indent=1, default=str)
    print(json.dumps(st, indent=1, default=str))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
