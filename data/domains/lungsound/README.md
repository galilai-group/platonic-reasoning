# Domain `lungsound`: paediatric lung auscultation recording <-> statement-style auscultation report (SPRSound)

An input is one stethoscope recording of a child's chest (SPRSound, Shanghai Children's Medical Center, Yunting model II
electronic stethoscope, 1 month to 18 years). Its text is a short report written from the recording's expert event
annotations, in the style of an ECG cart's statements: "Normal breath sounds." / "Continuous adventitious sounds:
wheezes. Discontinuous adventitious sounds: fine crackles." No recording-report pair is used for training except the
few-pair fits (`../lungsound-train/`). The text corpus (half A), the pool and training pairs (half B), val and test come
from pairwise disjoint patients. Raw data go to `runs/domains_raw/lungsound/` (`RAW` below).

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 1,231 | `text`, `patient`, `stem` | reports of every labelled recording of half-A patients (177), used as text only |
| `images.parquet` | 2,531 | `path`, `patient`, `stem` | every recording of half-B patients (356), no report (91 of them are Poor Quality) |
| `test.parquet` | 1,985 | `path`, `captions` (list of 1 str), `patient`, `age`, `sex`, `location`, `release`, `duration`, `stem` | every labelled recording of 295 test patients |
| `val.parquet` | 294 | same as test | every labelled recording of 40 val patients |
| `../lungsound-train/val.parquet` | 2,440 | same as test | the training pairs: every labelled recording of half B with its report (`fit:lungsound-train:<k>`) |
| `recordings.parquet` | 6,567 | `stem`, `patient`, `age`, `sex`, `location`, `release`, `source`, `orig_rate`, `duration`, `record`, `events`, `caption`, `split` | every SPRSound recording, its annotations and split |
| `anchor.txt` | | | the anchor model id (one line) |
| `modality.txt` | | | `lung sound recording` |
| `prompt.txt` | | | the instruction given to the audio-language baselines |
| `scripts/` | | | `download.sh` (SPRSound, OPERA code and checkpoints, the venv `runs/lungsound_venv`), `build.py` (this folder and `../lungsound-train/`) |

The build also writes a local `stats.json` (counts, finding frequencies, report distribution and checks), which is not
tracked.

**Audio.** `path` = absolute `RAW/wav16k/<stem>.wav`: 16 kHz mono PCM16, converted from SPRSound's 8 kHz mono PCM16
(scipy `resample_poly` x2, so nothing above 4 kHz). Duration 0.3-15.4 s (median 9.2, mean 11.4). The source headers
say nBlockAlign 4 for 16-bit mono, which scipy refuses; stdlib `wave` reads them. 16 kHz mono is the input rate of EAT,
of OPERA and of the audio front ends of Qwen3-Omni and Gemma, so these files feed every model directly; all clips are
under 30 s. `stem` = SPRSound file name `<patient>_<age>_<sex 0=M,1=F>_<location>_<recording no.>`; `location` p1-p4 =
left posterior, left lateral, right posterior, right lateral (p5-p8: extra sites, 2024-2025 releases).

## Reports (`platonic.modalities.lungsound.report`)

SPRSound annotates every respiratory event of a recording (start, end, type in Normal, Rhonchi, Wheeze, Stridor,
Coarse Crackle, Fine Crackle, Wheeze+Crackle) and, for the 2022-2023 releases, the record class (Normal, CAS, DAS,
CAS & DAS, Poor Quality). The report lists the adventitious types present, by class, in a fixed order:

- no adventitious event: `Normal breath sounds.`
- `Continuous adventitious sounds: <wheezes, rhonchi, stridor present>.` then `Discontinuous adventitious sounds: <fine crackles, coarse crackles present>.`
- a Wheeze+Crackle event adds wheezes and, if no fine or coarse crackle is present, `crackles` (type not given).

The record class implied by the events equals the annotators' record label for all of the 2022-2023 recordings. Poor
Quality recordings (227) and the 390 recordings without a patient number get no report. Reports are templated: 17
distinct strings overall, 11 in text, 13 in test; 1,229 of 1,231 text rows equal some test report (a property of the
data, not leakage). Test report distribution: Normal 1,403; fine crackles 280; wheezes 161; wheezes + fine crackles 56;
rhonchi 27; wheezes + crackles 25; coarse crackles 17; 6 rarer combinations 16.

## Metric (`platonic.modalities.lungsound.score(rows)`)

rows = `[{"pred": str, "refs": [str]}]`. A deterministic parser (`platonic.modalities.lungsound.findings`) maps any
report, template or free text, to a set of 8 findings: normal breath sounds, continuous adventitious sounds (CAS),
discontinuous adventitious sounds (DAS), wheezes, rhonchi, stridor, fine crackles, coarse crackles. Synonyms: crackl /
crepitation / rales; "fine"/"coarse" qualifiers; wheez, rhonch, strid; normal = "normal breath/lung/vesicular sounds",
"clear lungs", "no adventitious". A member implies its class (wheeze -> CAS, any crackle -> DAS). Negation: a term is
dropped if a cue (no, not, without, absent, negative for, free of, nor, none) precedes it in its clause (clauses split
at . ; : newline, "but", "however"), or if "not heard/present/detected/..." or "absent" follows it. "Normal" counts
only if no adventitious finding is stated. The primary score is `macro_f1`, the mean F1 over the findings with at least
20 positive references (7 on test; stridor has 5). Also returned: `micro_f1`, `record_acc` (Normal / CAS / DAS / CAS &
DAS), `exact` (same finding set), `named`, and the per-finding `f1`. Test finding counts: normal 1,403, DAS 389, fine
crackles 344, CAS 280, wheezes 246, rhonchi 29, coarse crackles 27, stridor 5.

## Splits (by patient, seed 0; `scripts/build.py`)

868 patient numbers (6,177 recordings) are sorted and permuted with `numpy.random.default_rng(0)`: whole patients go
to test while the labelled count stays at most 2,000 (295 patients, 1,985 recordings), then to val while at most 300
(40, 294); the remaining 533 patients are split 1/3 A (177: text only) and 2/3 B (356: audio pool, and its labelled
recordings with reports = training pairs). The patient sets of A, B, val and test are pairwise disjoint (asserted);
file stems are unique. Excluded: 390 recordings (BioCAS 2023: 47, 2024: 106, 2025: 237) whose file name has an empty
patient number, since their patient cannot be kept disjoint. SPRSound's own challenge splits are not used (its 2022
intra-patient test set shares 162 patients with its train set). Recordings per patient: median 5 (1-83), so val (40
patients) is small in patients, and test rows are correlated within a patient.

## Anchor

`worstchan/EAT-large_epoch20_pretrain`: EAT-large, the pretrain-only checkpoint (Chen et al., "EAT: Self-Supervised
Pre-Training with Efficient Audio Transformer", IJCAI 2024; HF `worstchan/EAT-large_epoch20_pretrain`, MIT), the same
anchor and code path as the `audiocaps` domain.

- **Training, no text.** EAT is pretrained from scratch on AudioSet-2M audio with an utterance-frame bootstrap
  objective (a data2vec-style EMA teacher predicts frame targets and a clip-level target from inverse-block-masked
  spectrogram patches). AudioSet labels and text are unused; the label-supervised `*_finetune_AS2M` checkpoints are
  not used. Its audio is YouTube: it never heard SPRSound or any auscultation dataset.
- **Reading.** `platonic/domain.py` sends any `.wav` list whose anchor name contains "EAT" to `domain._eat` (the
  authors' remote code). Input: 16 kHz mono, mean removed, Kaldi fbank with 128 mels and a 10 ms hop, the first 1,024
  frames (10.24 s), normalised as (x + 4.268) / (2 * 4.569); recordings longer than 10.24 s are truncated. Readout: the
  [CLS] token, 1,024-d.
- **Respiratory alternatives.** The three OPERA encoders (Zhang et al., NeurIPS 2024 D&B; code github
  `evelyn0414/OPERA` at `3622310e`, MIT; checkpoints HF `evelyn0414/OPERA` at `d8de4322`, CC-BY-NC-4.0), self-supervised
  on about 136k unlabelled breathing, cough and lung-sound recordings (COVID-19 Sounds, UK COVID-19, COUGHVID, ICBHI,
  HF_Lung; not SPRSound), are read by `platonic/modalities/lungsound.py` with `ANCHOR=evelyn0414/OPERA/operaCE`,
  `operaCT` (contrastive HT-SAT) or `operaGT` (MAE ViT-S); `download.sh` fetches their code and weights and builds the
  isolated venv `runs/lungsound_venv`, which adds only librosa, efficientnet_pytorch, torchlibrosa and seaborn. EAT was
  chosen over them on the validation split. The OPERA-CT checkpoint's hyper-parameters contain
  `from_pretrain: 'clap'`, which neither the paper nor the code mentions; its HT-SAT weights are as dissimilar from the
  three public CLAP HT-SAT audio encoders (MS-CLAP 2023, LAION-CLAP 630k and 630k-audioset) as from a random
  initialisation, so it is not a fine-tuned copy of those.
- **Excluded.** Audio-text models (CLAP, Pengi, audio-LLM encoders such as Whisper or Qwen-Audio), label-supervised
  audio classifiers (AST, PANNs, BEATs iter3+, EAT/SSLAM `finetune_AS2M`) and supervised lung-sound classifiers.

## Why out of distribution for audio-language models

Digital-stethoscope recordings of children's chests at 8 kHz, labelled by paediatric respiratory clinicians with
CAS/DAS event classes, are clinical data released only for the BioCAS challenges; captioning and audio-QA corpora
(AudioSet, AudioCaps, Clotho-style YouTube or Freesound audio, speech) do not contain auscultation with such labels.
AudioSet has YouTube "Breathing", "Wheeze" and "Cough" classes, which are microphone audio of a different acoustic
kind. The training data of Qwen3-Omni and Gemma are not public, so this cannot be verified against them.

## Sources, licences, sizes

- **SPRSound** (Zhang et al., "SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database", IEEE TBioCAS 2022;
  BioCAS 2022-2025 Grand Challenge releases): github `SJTU-YONGFU-RESEARCH-GRP/SPRSound` at commit
  `bca1e51422a42a042441010081519610ef3845d0` (licence file in the repository: CC BY 4.0). 6,567 distinct recordings in
  BioCAS2022 (train 1,949 + test 734), BioCAS2023 (871), BioCAS2024 (1,704), BioCAS2025 (1,309); the
  Classification, Detection and Compression folders repackage the same recordings and are not used. The 2024-2025 json
  files have events but no record label. `RAW/SPRSound` 4.3 GB (checkout), `RAW/wav16k` 2.3 GB.
- **EAT** (anchor) and **OPERA**: see Anchor. OPERA's code goes to `RAW/opera/src` and its checkpoints to
  `RAW/opera/ckpt` (`download.sh` prints their sha256).

## Exact commands

Run from the repository root; the build starts after the download has finished.

```bash
mkdir -p runs/logs; SB="sbatch $SLURM_CPU -o runs/logs/%x-%j.out"
$SB -J lungsound-dl --cpus-per-task=4 --mem=16G --time=2:00:00 --wrap "bash data/domains/lungsound/scripts/download.sh"
$SB -J lungsound-build --cpus-per-task=16 --mem=32G --time=1:00:00 --wrap "python -u -I data/domains/lungsound/scripts/build.py runs/domains_raw/lungsound data/domains/lungsound"
```

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test) is produced by `sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue
scripts/slurm/domain_levels.sh lungsound lungsound jepa-lungsound`; [docs/REPRODUCE.md](../../../docs/REPRODUCE.md)
gives the steps before it.

## Caveats

- EAT's AudioSet-2M pretraining audio is YouTube, not clinical: it never heard SPRSound. OPERA was pretrained on ICBHI
  and HF_Lung (adult lung sounds), never on SPRSound.
- Rhonchi, coarse crackles and stridor are rare (29, 27 and 5 test positives).
- `age` has one implausible value (55 years) as released; it is unused.
- Reports are written from event labels: they do not describe phase (inspiratory or expiratory), site or extent.
