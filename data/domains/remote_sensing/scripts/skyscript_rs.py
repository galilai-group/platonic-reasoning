# Aerial text corpus from the unfiltered SkyScript captions, without images.
# Usage: python -I skyscript_rs.py <raw_root> <out_dir>
import sys, pandas as pd
R, D = sys.argv[1], sys.argv[2]
a = pd.read_csv(f'{R}/skyscript/dataframe/SkyScript_train_unfiltered_5M.csv', usecols=['title', 'title_multi_objects'])
b = pd.read_csv(f'{R}/skyscript/dataframe/SkyScript_train_unfiltered_5M_language_polished.csv', usecols=['title_raw'])
print('rows rule-based', len(a), 'rows polished', len(b))
parts = []
for src, s in [('rule_multi', a.title_multi_objects), ('rule_single', a.title), ('llm_polished', b.title_raw)]:
    u = s.dropna().astype(str).str.strip().drop_duplicates()
    print(src, 'unique', len(u), 'mean words', round(u.str.split().str.len().mean(), 1))
    parts.append(pd.DataFrame({'text': u.values, 'source': src}))
out = pd.concat(parts, ignore_index=True)
out.to_parquet(f'{D}/extra_skyscript_text.parquet', index=False)
print('total rows', len(out))
for src in ['rule_multi', 'rule_single', 'llm_polished']:
    print(src, out[out.source == src].text.sample(3, random_state=0).tolist())
