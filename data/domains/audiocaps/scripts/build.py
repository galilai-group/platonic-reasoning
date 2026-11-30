"""Build data/domains/audiocaps, with audio clips in place of images.
Usage: python -I build.py audiocaps"""
import glob, json, os, sys, wave
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = os.environ.get('PLATONIC_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')))
RAW = f'{ROOT}/runs/domains_raw/audio'
SEED, NVAL = 0, 300


def wav_info(path):
    """(sr, channels, seconds, ok) of a WAV file, decoding every frame."""
    try:
        with wave.open(path) as w:
            sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16 if w.getsampwidth() == 2 else np.uint8)
            return sr, ch, n / sr, bool(n > 0 and x.size == n * ch and np.isfinite(x).all())
    except Exception:
        return 0, 0, 0.0, False


def split_ab(keys):
    keys = sorted(keys)
    perm = np.random.default_rng(SEED).permutation(len(keys))
    h = len(keys) // 2
    return [keys[i] for i in perm[:h]], [keys[i] for i in perm[h:]]


def sample_val(keys):
    keys = sorted(keys)
    return [keys[i] for i in sorted(np.random.default_rng(SEED).choice(len(keys), NVAL, replace=False))]


def write(name, text, images, test, val, stats):
    out = f'{ROOT}/data/domains/{name}'
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({'text': text}).to_parquet(f'{out}/text.parquet', index=False)
    pd.DataFrame({'path': images}).to_parquet(f'{out}/images.parquet', index=False)
    test.to_parquet(f'{out}/test.parquet', index=False)
    val.to_parquet(f'{out}/val.parquet', index=False)
    json.dump(stats, open(f'{out}/stats.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))


def ac_shard(f):
    """Write the clips of one shard; return its caption rows."""
    split = os.path.basename(f).split('-')[0]
    d = f'{RAW}/audiocaps/audio/{split}'
    os.makedirs(d, exist_ok=True)
    t = pq.read_table(f)
    rows, seen = [], {}
    for r in t.to_pylist():
        key = f"{r['youtube_id']}_{r['start_time']}"
        path = f'{d}/{key}.wav'
        b = r['audio']['bytes'] if r['audio'] else None
        if key not in seen:
            if b:
                tmp = path + f'.tmp{os.getpid()}'
                with open(tmp, 'wb') as fh:
                    fh.write(b)
                os.replace(tmp, path)
            seen[key] = len(b) if b else 0
        rows.append(dict(split=split, key=key, youtube_id=r['youtube_id'], start_time=r['start_time'],
                         audiocap_id=r['audiocap_id'], caption=r['caption'], path=path, nbytes=len(b) if b else 0))
    return rows


def audiocaps():
    files = sorted(glob.glob(f'{RAW}/audiocaps/hf/data/*.parquet'))
    assert len(files) == 412 + 20 + 41, len(files)
    if os.path.exists(f'{RAW}/audiocaps/clips.parquet'):  # resume
        df = pd.read_parquet(f'{RAW}/audiocaps/all_captions.parquet')
        df['path'] = [f'{RAW}/audiocaps/audio/{s}/{k}.wav' for s, k in zip(df.split, df.key)]
        clips = pd.read_parquet(f'{RAW}/audiocaps/clips.parquet')
    else:
        with Pool(16) as p:
            df = pd.DataFrame([r for rows in p.imap_unordered(ac_shard, files) for r in rows])
        df.drop(columns='path').to_parquet(f'{RAW}/audiocaps/all_captions.parquet', index=False)
        clips = df.drop_duplicates('key')[['split', 'key', 'path', 'nbytes']]
        with Pool(16) as p:
            info = p.map(wav_info, clips.path.tolist(), chunksize=64)
        clips = clips.assign(sr=[i[0] for i in info], ch=[i[1] for i in info], sec=[i[2] for i in info], ok=[i[3] for i in info])
        clips.to_parquet(f'{RAW}/audiocaps/clips.parquet', index=False)
    good = set(clips[clips.ok].key)
    df = df[df.key.isin(good)]
    assert (df.groupby('key').split.nunique() == 1).all(), 'clip in several splits'
    yt = df.groupby('youtube_id').split.agg(set)
    caps = df.groupby('key').agg(path=('path', 'first'), captions=('caption', list), split=('split', 'first'),
                                 youtube_id=('youtube_id', 'first')).reset_index()
    tr, va, te = (caps[caps.split == s] for s in ['train', 'validation', 'test'])
    A, B = split_ab(tr.key.tolist())
    tA, tB = tr.set_index('key').loc[A], tr.set_index('key').loc[B]
    text = [c for cs in tA.captions for c in cs]
    vk = sample_val(va.key.tolist())
    test = te.sort_values('key')[['path', 'captions', 'key']].rename(columns={'key': 'id'}).reset_index(drop=True)
    val = va.set_index('key').loc[vk].reset_index()[['path', 'captions', 'key']].rename(columns={'key': 'id'})
    testcaps = set(c for cs in te.captions for c in cs)
    stats = dict(
        source='OpenSound/AudioCaps', rows_per_split=df.split.value_counts().to_dict(),
        clips_per_split=caps.split.value_counts().to_dict(), clips_failed_decode=int((~clips.ok).sum()),
        youtube_ids_in_several_splits=int((yt.map(len) > 1).sum()),
        test_clips=len(test), test_captions_per_clip=pd.Series([len(c) for c in test.captions]).value_counts().to_dict(),
        val_clips=len(val), train_clips=len(tr), A_clips=len(A), B_clips=len(B), text_rows=len(text),
        images_rows=len(B), text_rows_equal_to_a_test_caption=int(sum(t in testcaps for t in text)),
        sr_channels={f'{a}Hz_{b}ch': int(n) for (a, b), n in clips.groupby(['sr', 'ch']).size().items()},
        seconds=clips.sec.describe().round(2).to_dict())
    write('audiocaps', text, list(tB.path), test, val, stats)


if __name__ == '__main__':
    {'audiocaps': audiocaps}[sys.argv[1]]()
