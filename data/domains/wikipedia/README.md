# wikipedia: plain English Wikipedia sentences for PVS on photographs

`text.parquet`: the first 250,000 sentences of `runs/wiki/sentences-10000000.parquet` (`python -m scripts.wiki sentences
10000000`: 8-60 words, WIT-1024 captions removed; block 0 of the 10M corpus). Text only. Views are scored with
`platonic/domain.py reward` on coco-karpathy. `modality.txt`: the modality name the generic PVS prompts use.

```bash
python -c "import pyarrow.parquet as pq; pq.write_table(pq.read_table('runs/wiki/sentences-10000000.parquet').slice(0, 250000), 'data/domains/wikipedia/text.parquet')"
```
