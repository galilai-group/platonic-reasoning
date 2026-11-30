# lungsound-train: 2,440 training pairs (the pool of few-pair fits)

Every labelled recording of the unlabelled pool's patients (half B, 356 patients; `../lungsound/images.parquet` holds
their 2,531 recordings, including 91 Poor Quality ones without a report), each with its report (`captions`, one
string; same columns as `../lungsound/test.parquet`). Only for fits on k pairs (`fit:lungsound-train:<k>`: seed-0
shuffle, first k); never a test or validation row. Patients are disjoint from the text corpus (half A), val and test.
Built by `../lungsound/scripts/build.py`.
