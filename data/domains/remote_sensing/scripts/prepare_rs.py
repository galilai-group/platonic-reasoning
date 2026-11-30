# Extract the RSICD, UCM, Sydney and NWPU images and find near-duplicate candidate pairs.
# Usage: python -I prepare_rs.py <raw_root>
import sys, os, json, glob, zipfile, tarfile, hashlib
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image

R = sys.argv[1]


def extract():
    if not os.path.isdir(f'{R}/rsicd/extracted/RSICD_images'):
        zipfile.ZipFile(f'{R}/rsicd/lfs/RSICD_images.zip').extractall(f'{R}/rsicd/extracted')
    if not os.path.isdir(f'{R}/sydney/extracted/images'):
        zipfile.ZipFile(f'{R}/sydney/hf_isaaccorley/Sydney_captions.zip').extractall(f'{R}/sydney/extracted')
    if not os.path.isdir(f'{R}/nwpu/extracted/NWPU_images'):
        tarfile.open(f'{R}/nwpu/lfs/NWPU_images.tar.gz').extractall(f'{R}/nwpu/extracted', filter='data')
    fix = f'{R}/nwpu/extracted/NWPU_images/airplane/airplane_111.jpg'  # absent from NWPU_images.tar.gz
    if not os.path.exists(fix):
        t = tarfile.open(f'{R}/nwpu/hf_khangtruong/02_NWPU_RESISC45.tar')
        open(fix, 'wb').write(t.extractfile('02_NWPU_RESISC45/airplane/airplane_111.jpg').read())
    os.makedirs(f'{R}/ucm/images', exist_ok=True)
    kt = glob.glob(f'{R}/ucm/hf_khangtruong/data/*.parquet')[0]
    for r in pq.read_table(kt, columns=['image']).column('image').to_pylist():
        p = f"{R}/ucm/images/{r['path']}"
        if not os.path.exists(p): open(p, 'wb').write(r['bytes'])
    p = f'{R}/ucm/images/2100.tif'  # absent from KhangTruong/UCM
    if not os.path.exists(p):
        z = zipfile.ZipFile(f'{R}/ucm/ucmerced_landuse/UCMerced_LandUse.zip')
        open(p, 'wb').write(z.read('UCMerced_LandUse/Images/tenniscourt/tenniscourt99.tif'))


def records():
    out = []
    for ds, js in [('rsicd', f'{R}/rsicd/gh/dataset_rsicd.json'), ('ucm', f'{R}/ucm/hf_khangtruong/dataset.json')]:
        for x in json.load(open(js))['images']:
            out.append((ds, x['filename'], x['split'], [s['raw'] for s in x['sentences']]))
    for x in json.load(zipfile.ZipFile(f'{R}/sydney/hf_isaaccorley/Sydney_captions.zip').open('dataset.json'))['images']:
        out.append(('sydney', x['filename'], x['split'], [s['raw'] for s in x['sentences']]))
    for cls, xs in json.load(open(f'{R}/nwpu/gh/dataset_nwpu.json')).items():
        for x in xs:
            out.append(('nwpu', x['filename'], x['split'], [x['raw']] + [x[f'raw_{i}'] for i in range(1, 5)]))
    root = {'rsicd': f'{R}/rsicd/extracted/RSICD_images', 'ucm': f'{R}/ucm/images', 'sydney': f'{R}/sydney/extracted/images'}
    df = pd.DataFrame(out, columns=['dataset', 'filename', 'split', 'captions'])
    df['path'] = [f"{R}/nwpu/extracted/NWPU_images/{f.rsplit('_', 1)[0]}/{f}" if d == 'nwpu' else f'{root[d]}/{f}'
                  for d, f in zip(df.dataset, df.filename)]
    return df


def feats(path):
    im = Image.open(path); im.load(); fmt, size, mode = im.format, im.size, im.mode
    a = np.asarray(im.convert('RGB'))
    g = Image.fromarray(a).convert('L')
    d = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (d[:, 1:] > d[:, :-1]).ravel()
    dh = int(np.packbits(bits).view('>u8')[0])
    th = np.asarray(g.resize((32, 32), Image.BILINEAR), dtype=np.uint8)
    return fmt, size[0], size[1], mode, hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest(), dh, th


if __name__ == '__main__':
    extract()
    df = records()
    miss = [p for p in df.path if not os.path.exists(p)]
    print('records', len(df), 'missing files', len(miss), miss[:5], flush=True)
    F = [feats(p) for p in df.path]
    df['format'], df['w'], df['h'], df['mode'], df['md5'] = zip(*[f[:5] for f in F])
    df['dhash'] = np.array([f[5] for f in F], dtype=np.uint64)
    th = np.stack([f[6] for f in F])
    print(df.groupby('dataset')[['format', 'mode']].value_counts().to_string())
    print(df.groupby('dataset')[['w', 'h']].agg(['min', 'max']).to_string())
    # candidates: dHash Hamming <= 10, then thumbnail MAD
    h = df.dhash.values; pairs = []
    for i0 in range(0, len(h), 2000):
        x = np.bitwise_count(h[i0:i0 + 2000, None] ^ h[None, :])
        i, j = np.nonzero(x <= 10); k = j > i + i0
        pairs += list(zip(i[k] + i0, j[k], x[i[k], j[k]]))
    P = pd.DataFrame(pairs, columns=['i', 'j', 'ham'])
    P['mad'] = [np.abs(th[a].astype(np.int16) - th[b]).mean() for a, b in zip(P.i, P.j)]
    P['exact'] = [df.md5[a] == df.md5[b] for a, b in zip(P.i, P.j)]
    df.drop(columns=['captions']).to_parquet(f'{R}/manifest_feats.parquet')
    df[['dataset', 'filename', 'split', 'captions', 'path']].to_parquet(f'{R}/manifest_records.parquet')
    np.save(f'{R}/thumbs32.npy', th)
    P.to_parquet(f'{R}/dup_candidates.parquet')
    print('candidate pairs', len(P), 'exact', int(P.exact.sum()), 'mad<=2', int((P.mad <= 2).sum()), 'mad<=4', int((P.mad <= 4).sum()))
