# eeg-train: 11,964 training pairs (sleep-EEG epoch, technologist scoring caption)

The epochs of the unlabeled pool `data/domains/eeg/images.parquet` (300 half-B subjects, 40 random scored epochs each,
minus 36 with a flat EEG channel), each with its caption. Same columns as `eeg/test.parquet`: `path`, `captions`
(list of 1 str), `record`, `epoch`, `stage`. Only fits maps (`fit:eeg-train:<k>`: the first k after a seed-0 shuffle);
never a test or validation row. Built by `data/domains/eeg/scripts/c2018.py build` (see `data/domains/eeg/README.md`).
