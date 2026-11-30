# Build the remote_sensing tables from the outputs of prepare_rs.py.
# Usage: python -I build_rs.py <raw_root> <out_dir> <max_hamming> <max_thumb_mad>
import sys, os
import numpy as np, pandas as pd
from PIL import Image

R, D, HAM, MAD = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
SEED, VAL_PER_DS, ORDER = 0, 125, ['rsicd', 'ucm', 'sydney', 'nwpu']
norm = lambda s: ' '.join(s.split())

df = pd.read_parquet(f'{R}/manifest_records.parquet')
P = pd.read_parquet(f'{R}/dup_candidates.parquet')
E = P[P.exact | ((P.ham <= HAM) & (P.mad <= MAD))]

# union-find: duplicate group per image
par = np.arange(len(df))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for i, j in zip(E.i, E.j): par[find(i)] = find(j)
df['group'] = [find(i) for i in range(len(df))]
gsize = df.group.map(df.group.value_counts())
print('dup edges', len(E), 'images in dup groups', int((gsize > 1).sum()), 'groups', int(df[gsize > 1].group.nunique()))
print('cross-split dup groups', int((df[gsize > 1].groupby('group').split.nunique() > 1).sum()),
      'cross-dataset dup groups', int((df[gsize > 1].groupby('group').dataset.nunique() > 1).sum()))

test_g = set(df.group[df.split == 'test'])
df['role'] = ''
df.loc[df.split == 'test', 'role'] = 'test'
# val: official val images not duplicating test, per dataset
for ds in ORDER:
    c = df[(df.dataset == ds) & (df.split == 'val') & ~df.group.isin(test_g)].sort_values('filename')
    pick = c.sample(n=min(VAL_PER_DS, len(c)), random_state=SEED).index
    df.loc[pick, 'role'] = 'val'
val_g = set(df.group[df.role == 'val'])
df.loc[(df.split == 'val') & (df.role == ''), 'role'] = 'excluded:val_not_sampled'
df.loc[(df.split == 'val') & (df.role == 'excluded:val_not_sampled') & df.group.isin(test_g), 'role'] = 'excluded:val_dup_of_test'
tr = df.split == 'train'
df.loc[tr & df.group.isin(test_g), 'role'] = 'excluded:train_dup_of_test'
df.loc[tr & (df.role == '') & df.group.isin(val_g), 'role'] = 'excluded:train_dup_of_val'

# halves A/B: shuffled duplicate groups fill A to half of each dataset
for ds in ORDER:
    m = tr & (df.role == '') & (df.dataset == ds)
    half = m.sum() / 2
    prior = df[df.role.isin(['A', 'B'])].groupby('group').role.first()  # groups keep the half of an earlier dataset
    inh = m & df.group.isin(prior.index)
    df.loc[inh, 'role'] = df.group[inh].map(prior)
    m = m & ~inh
    first = df[m].groupby('group').filename.min().sort_values()  # stable order
    g = df[m].groupby('group').size().loc[first.index]
    perm = np.random.default_rng(SEED).permutation(len(g))
    n, A = int((df.role[inh] == 'A').sum()), set()
    for k in g.index[perm]:
        if n >= half: break
        A.add(k); n += g[k]
    df.loc[m & df.group.isin(A), 'role'] = 'A'
    df.loc[m & (df.role == ''), 'role'] = 'B'
assert (df.role != '').all()
assert (df[df.role.isin(['A', 'B'])].groupby('group').role.nunique() == 1).all()  # no dup group straddles A/B

os.makedirs(D, exist_ok=True)
a = df[df.role == 'A']
text = pd.DataFrame([(norm(t), d) for caps, d in zip(a.captions, a.dataset) for t in dict.fromkeys(map(norm, caps))],
                    columns=['text', 'dataset'])
text.to_parquet(f'{D}/text.parquet', index=False)
df[df.role == 'B'][['path', 'dataset']].to_parquet(f'{D}/images.parquet', index=False)
for s in ['test', 'val']:
    x = df[df.role == s][['path', 'captions', 'dataset']].copy()
    x['captions'] = [[norm(t) for t in c] for c in x.captions]
    x.to_parquet(f'{D}/{s}.parquet', index=False)
df.drop(columns=['captions']).to_parquet(f'{R}/split_manifest.parquet', index=False)

print(pd.crosstab(df.dataset, df.role, margins=True).loc[ORDER + ['All']].to_string())
print('text rows per dataset', text.groupby('dataset').size().to_dict(), 'total', len(text),
      'padding duplicates dropped', int(sum(len(c) for c in a.captions) - len(text)))
tc = {norm(t) for c in df[df.role == 'test'].captions for t in c}
print('text rows whose exact string also appears among test references:', int(text.text.isin(tc).sum()),
      f'({text.text.isin(tc).mean():.3f}); unique text strings {text.text.nunique()}')

# verify every path opens
if os.environ.get('SKIP_VERIFY'): sys.exit(0)
bad = []
for f in ['images', 'test', 'val']:
    for p in pd.read_parquet(f'{D}/{f}.parquet').path:
        try:
            im = Image.open(p); im.load()
        except Exception as e:
            bad.append((f, p, repr(e)))
print('unreadable paths', len(bad), bad[:5])
assert not bad
