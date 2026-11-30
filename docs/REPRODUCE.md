# Reproducing the paper

[Back to the README](../README.md) · [Usage](USAGE.md) · [Model cards](../release/cards/) · [SLURM launchers](../scripts/slurm/) · [Run recipes](../runs.csv)

This repository holds the code and instructions behind every figure and table of the main paper. It ships no results:
each step below writes its outputs under `runs/` (and the result tables under `data/`), and
[`paper/figures.sh`](../paper/figures.sh) turns them into the paper's figures and tables.

## Setup

- **Python.** Python 3.11, `pip install -e ".[paper,dev]"`. Some steps run in separate environments (vLLM, PEFT, the
  zero-pair maps, caption scoring); [`scripts/ENVIRONMENTS.md`](../scripts/ENVIRONMENTS.md) lists them with their
  versions, and each script names the one it needs.
- **Libraries.** Every JEPA and decoder trains through `train.py`, which extends
  [prh-proof](https://github.com/galilai-group/prh-proof)'s `train.py` and runs through
  [stable-pretraining](https://github.com/galilai-group/stable-pretraining)'s `Manager` (checkpoints, requeue, run
  folders). prh-proof is pinned at commit `5f66089` (its release plus backward-compatible additions the paper needs:
  `train.py --distinct-views`, `--features`, `--freeze-embeddings`, `--keep-epochs`; `prh.features.embed_texts(pool=...)`;
  `evaluate.py wit-embed --pool`, `report --cls`; `prh.models.LMDecoder(n_slots=...)`). Besides the installed package, a
  prh-proof checkout is needed for its data, its reference image features (`runs/ref/flickr_dinov2`, `flickr_dinov2_all`, `coco5k_dinov2`, and
  `flickr_{dinov2,dinov2-l,dinov2-g,dinov3-l,dinov3-h,mae-h,ijepa-h}_all`, made by prh-proof's `evaluate.py embed ... --pairs
  flickr-all` as in its `docs/reproduce.md`) and its `evaluate.py`:
  put it next to this repository or set `$PRH_PROOF` (`platonic` puts it on the path).
- **Running.** Run everything from the repository root: Python steps as modules (`python -m scripts.<name>`, `python -m
  platonic.<name>`, `python -m paper.<name>`), launchers as `sbatch $SLURM_GPU scripts/slurm/<name>.sh ...` or `bash
  scripts/slurm/<name>.sh ...` (those that submit jobs themselves). Environment variables:

  | Variable | Meaning |
  |---|---|
  | `SLURM_GPU`, `SLURM_CPU`, `SLURM_LOW` | the sbatch options of your site for GPU jobs, CPU jobs and preemptible GPU jobs, e.g. `export SLURM_GPU="--partition=<name> --account=<name>"`; unset: the scheduler's defaults |
  | `PLATONIC_ROOT` | the repository root (default: the submission directory) |
  | `PY` | the main environment's python (default `python`) |
  | `VIEWS_PYTHON`, `VIEWS_ENGINE`, `VIEWS_LM` | the python, engine (`hf` or `vllm`) and model of the view writers (`platonic/generate.py`; defaults `python`, `hf`, Qwen2.5-7B-Instruct) |
  | `PRH_PROOF` | the prh-proof checkout (default: next to this repository) |
  | `JAVA_HOME`, `CUDA_LIBS` | java for METEOR; an extra `LD_LIBRARY_PATH` entry some VLM jobs need |

- **Trained runs.** [`runs.csv`](../runs.csv) gives the recipe of every trained run under a name: a `python train.py`
  command (submit it as `sbatch $SLURM_GPU scripts/slurm/train.sh <its arguments>`) or a launcher line. After a run
  finishes, register it: `python -m platonic.runs register <name> <job> [epoch]` (the run folder comes from
  stable-pretraining's `runs/.slurm_index/<job>`; the recipe says which epoch; the local registry is
  `runs/registry.csv`). Every script and launcher that takes a checkpoint then takes the name, and shell steps read it
  with `$(python -m platonic.runs ckpt <name>)`.
- **Zero-pair seeds.** The levels launchers write each domain's zero-pair seed (the best unpaired objective of three)
  to `runs/domains/<domain>/zp_seed.txt`; [`data/domains/zero_pair_seeds.txt`](../data/domains/zero_pair_seeds.txt)
  holds the paper's picks, read when that file is absent.

## Data

Each domain folder `data/domains/<domain>/` has a README with the sources, licences and exact download and build
commands; the build writes `text.parquet` (the unpaired corpus), `images.parquet` (the unlabeled pool of the other
modality), `val.parquet` and `test.parquet` (`path`, `captions`). `anchor.txt` names the frozen encoder, `modality.txt`
the word the generic PVS prompts use, and `prompt.txt` the VLMs' instruction.

| Paper | Domains |
|---|---|
| Sec. 3.2 (Flickr30k) | `flickr-train`; Flickr30k and its DINOv2 features come with prh-proof |
| Sec. 3.3 (Wikipedia, photo captioner) | `wikipedia`, `wiki-photos`, `coco-karpathy` (and `-gl`, `-gl7`), `coco-train`, `coco-caps-unpaired`, `coco-views-unpaired` |
| Sec. 4 (14 domains) | `remote_sensing`, `audiocaps`, `cxr` and `cxr-rex`, `chebi`, `protein`, `msrvtt`, `galaxy`, `physics`, `eeg`, `wearable`, `lungsound`, `bioacoustics`, `insectfrog`; their `-train` (pairs that only fit maps; `python -m scripts.train_pairs` for audiocaps, remote_sensing, cxr), `-views` (corpora with their views, `python -m scripts.views_textpool`) and `-img` (signals drawn for the VLMs) folders |
| Sec. 4.3 (open questions) | `physdyn-oqa` (written by `scripts/dynqa.py vlmdata`) |

## Sec. 3.2: Platonic View Search on Flickr30k (fig:flickr, fig:reward_vs_test, fig:pairs, tab:stable)

1. Candidate views by a language model: `sbatch $SLURM_GPU --array=0-<8 x prompts - 1> scripts/slurm/gen_flickr.sh <prompt>...`
   (the prompts of `platonic/generate.py`; `<prompt>-b` draws more samples), then `python -m platonic.discover gen <prompt>`.
   The other positive lists: `python -m platonic.discover oracle` and `solo gen-imagine`; once `bad-s0`, `oracle-paper-s0` and
   `imagine-s0` are trained and registered, their embeddings `python -m scripts.embed runs/emb bad0=$(python -m platonic.runs
   ckpt bad-s0) good0=$(... oracle-paper-s0) imagine0=$(... imagine-s0)` and the neighbour lists `python -m platonic.discover
   knn bad0 0 4` (no pair), `knn bad0 32 4 val` (validation pairs), `knn bad0 <r> <K> train1000` for (32, 4), (32, 16) and
   (64, 4), `knn good0 32 4 train1000`, `knn imagine0 32 4 train1000`; round 2: `bash scripts/slurm/round.sh r1cert32
   $(python -m platonic.runs ckpt cert32val-s0) 32 4 $SLURM_GPU`.
2. Train every Flickr30k text JEPA of `runs.csv` (its `views` column names the arm; three seeds of the main arms) and register it.
3. `python -m scripts.results` (reward and test score of every registered run: `data/flickr.csv`), `python -m scripts.pairs`
   (`data/pairs.csv`), `python -m paper.analysis search` (`data/search.csv`, fig:reward_vs_test).
4. tab:stable (typed into the paper): the top rows are the `stable` recipe's mean R@1 and R@5 over three seeds in
   `data/search.csv`; the image families come from `sbatch $SLURM_GPU scripts/slurm/families.sh bad=$(python -m platonic.runs
   ckpt bad-s0) oracle=$(... oracle-s0) imagine=$(... imagine-s0) detail=$(... imagine-detail-s0)`
   (`runs/results/families/families.txt`), STS-B and COCO-5k from `python -m paper.tables sts coco_transfer`.

## Sec. 3.3: Platonic JEPAs of language at scale (tab:wiki1m, fig:models, tab:captioner, fig:captioner_pairs)

1. Sentences: `python -m scripts.wiki sentences 1000000` and `... 10000000`.
2. Wikipedia-1M (tab:wiki1m): `sbatch $SLURM_GPU --array=0-<P x N - 1> scripts/slurm/gen_corpus.sh wiki-1000000 <N> para
   wiki-imagine wiki-caption`; `python -m platonic.discover plain wiki-1000000` and `gen <prompt> wiki-1000000`; train and
   register the four `wiki1m-*` runs; `python -m scripts.results` and `python -m paper.analysis search`. The table (typed into
   the paper) is the rows `domain == wiki1m` of `data/search.csv` (reward, test R@1, R@5, mutual 10-NN).
3. Wikipedia-10M: blocks of 250,000 sentences rewritten twice by `wiki-imagine` (lines `wiki-imagine <block> 10000000` and
   `wiki-imagine-b <block> 10000000`, blocks 0-39, in a queue file read by `sbatch $SLURM_GPU scripts/slurm/gen_node.sh
   <queue>`), the sentences alone in the same blocks `python -m scripts.wiki blocks`, then
   `scripts/slurm/wiki10m_launch.sh baselines`, `imagine2` and `pretrained large 3e-5`; register the four
   `wiki10m-*` runs at epoch 29.
4. fig:models: the language models with `bash scripts/slurm/new_llms.sh` (`scripts/lmeval.py align`); the ten models of the
   PRH paper (Qwen2.5 0.5B to 72B, Mistral-7B, Llama-3 8B and 70B) are read from prh-proof's public
   `paper/data/llm_scale.csv` (same protocol); the sentence encoders with `sbatch $SLURM_GPU scripts/slurm/report.sh
   gte=gte-base mpnet=all-mpnet-base-v2`; our JEPAs with `bash scripts/slurm/readouts.sh wiki10m-imagine2-e29=<ckpt>
   wiki10m-l-pre-e29=<ckpt> wiki10m-bad-e29=<ckpt> wiki10m-ntp-e29=<ckpt>` (checkpoints from `platonic.runs ckpt`); the
   oracle and recaption points are prh-proof's 940M-image runs (its own recipe), read the same way under the names of
   `paper/tables.py` `JEPAS`. Then `python -m paper.tables wit_models`.
5. Photo captioner: `bash scripts/slurm/photo_decoders.sh` (the three text-only decoders, registered at epoch 1); the
   unpaired COCO pools `python -m scripts.coco_unpaired`, `scripts/slurm/pvs_scale.sh queue <workers>
   coco-caps-unpaired:pvs-imagine`, `bash scripts/slurm/domain.sh combine coco-caps-unpaired pvs-imagine 4`, `python -m
   scripts.views_textpool coco-caps-unpaired coco-caps-unpaired-pvs-imaginex4 coco-views-unpaired`; then `sbatch $SLURM_GPU
   scripts/slurm/photo_captions.sh table curve zeropair`. VLMs: out of the box `scripts/slurm/vlm_submit.sh <name> <model>
   coco-karpathy` for `qwen2.5-vl-7b`, `qwen2.5-vl-32b`, `internvl3-8b`, `llava-ov-7b`; fine-tuned on k COCO pairs
   `scripts/slurm/vlmft_submit.sh <name> venv-peft "<k> <epochs> --domain coco-karpathy --model <model>"` for Qwen2.5-VL-7B
   and Qwen3.8-27B. Then `python -m paper.tables domain_captions domain_vlm`. tab:captioner (typed into the paper) is read
   from `data/domain_captions.csv` (`CIDEr` of the tags `capsdec-*` of `photo_captions.sh table`, val and test) and
   `data/domain_vlm.csv` (zero-shot VLMs); its published rows are quoted from their papers.

## Sec. 4.1: Platonic View Search in 14 domains (tab:pvs, tab:views_main)

Per domain (`<views domain>` writes the views, `<eval domain>` scores them: `wikipedia coco-karpathy`, `cxr-rex cxr`, else
the same name): `scripts/slurm/pvs_domain.sh queue <workers> <views domain>...`, then `scripts/slurm/pvs_domain.sh chain
<views domain> <eval domain>` (one BERT-S JEPA per candidate, its reward on the validation pairs and its alignment on the
test pairs), then `scripts/slurm/pvs_stability.sh <views domain> <eval domain>`; `python -m paper.tables pvs_rewards
pvs_stability`. tab:views_main reads the pick's views of `remote_sensing` and `chebi` (`scripts/slurm/pvs_scale.sh queue
<workers> remote_sensing:pvs-imagine chebi:pvs-report` and `bash scripts/slurm/domain.sh combine <domain> <pick> 4`) through
`python -m paper.analysis gallery`, which also writes the Flickr30k example of the teaser.

## Sec. 4.2: Captioning and retrieval from few pairs (fig:vlm_curves, fig:teaser, fig:gallery_main)

1. Scale each domain's pick: `scripts/slurm/pvs_scale.sh queue <workers> <domain>:<pick>` and `train <domain> <pick> 4`
   (the `jepa-*` rows of `runs.csv`, registered at epoch 29); the aerial decoder `bash scripts/slurm/domain_decoders.sh
   jepa-remote_sensing dec-rs remote_sensing 200000`.
2. Levels (rotations from 10 pairs to all, anchored maps, the zero-pair map, their captions on validation and test):
   `scripts/slurm/levels_chain.sh <domain> <domain> <domain>-<pick>x4 <training job>` for eeg, wearable, physics,
   lungsound, bioacoustics, insectfrog; `sbatch ... scripts/slurm/domain_levels.sh audiocaps sound jepa-audiocaps`,
   `TD=cxr-rex-views sbatch ... scripts/slurm/domain_levels.sh cxr cxr jepa-cxr`, `DEC=dec-rs sbatch ... scripts/slurm/domain_levels.sh remote_sensing aerial jepa-remote_sensing`;
   photographs: `photo_captions.sh` (Sec. 3.3). Other draws of the pairs: `scripts/slurm/domain_draws.sh <domain> <tab>
   <JEPA> <draw> <w>` for draws 1 and 2 (`w`: the weight draw 0 chose). Pairs selected with the anchor (draws 100 to 102):
   `python -m scripts.select_pairs <domain> <domain>-train 10` for the six domains of `levels_chain.sh`, after their
   levels (it writes `data/domains/<domain>-train/select-k10-d<draw>.json`), then `scripts/slurm/domain_draws.sh <domain>
   <tab> <JEPA> <draw> <w> 10` for draws 100, 101 and 102. The captions that read no input:
   `python -m platonic.domain caption <domain> none consensus` for coco-karpathy, remote_sensing, audiocaps and cxr.
3. VLMs: the signals drawn as images (`python -m scripts.eeg_images 3000` then `... 3000 draws`, the same for
   `scripts.wearable_images`, `python -m scripts.physics_images 3000 grid`, `... 3000 last` and `... 3000 last draws`); out
   of the box `scripts/slurm/vlm_submit.sh`;
   fine-tuned on our k pairs, per benchmark, model and k, the three configurations of `scripts/vlm_select.py` (the original
   recipe, `--vision --lr 1e-4 --tag v2lr1e-4` and `--vision --lr 3e-4 --tag v2lr3e-4` with twice the epochs, each `--no-test`;
   `scripts/slurm/tasks/vlm_physdyn_k10.txt` shows the lines) run by `sbatch $SLURM_GPU --gres=gpu:8 --cpus-per-task=128 --mem=1600G --time=24:00:00 scripts/slurm/pack.sh <task file>`; then `python -m
   scripts.vlm_select tuned <bench>...` and `bash scripts/slurm/vlm_select_submit.sh tuned` (tests the chosen ones); draws 1
   and 2 of the chosen configuration (task lines with `--tag <tag>-d<d> --draw <d> --no-test`), then `python -m
   scripts.vlm_select draws <bench>...` and `bash scripts/slurm/vlm_select_submit.sh draws`; `sbatch $SLURM_GPU
   scripts/slurm/cxr_repick.sh` (X-rays, by CheXbert); `python -m scripts.vlm_summary`. On the selected pairs (the `draws`
   renderings above also draw them once the selections exist): the chosen configuration at 10 pairs as task lines with
   `--tag <tag>-d<d> --draw <d>` for d = 100, 101, 102, without `--no-test` (each run chooses its epoch on validation and is
   tested).
4. `python -m scripts.curves` (`runs/domains/curves.json`); `python -m scripts.robustness floors`; the training-free baselines
   and ours-plus `python -m scripts.baselines eeg physics lungsound` and `python -m scripts.ours_plus 0,1,2 eeg physics
   lungsound`, and on the selected pairs `python -m scripts.ours_plus 100,101,102 eeg physics wearable lungsound
   bioacoustics insectfrog --ks 10`; `python -m scripts.robustness draws` (`runs/domains/robustness.json`, the teaser's
   bars), then `python -m scripts.robustness sel` (`data/comparison_sel.csv`: ours, ours-plus and the VLMs on the selected
   pairs beside the random draws); `python -m scripts.retrieval_ours` (the gallery's retrieval).

## Sec. 4.3: Reasoning (tab:reasoning, tab:openqa, fig:reasoning_examples, fig:incontext)

**VQAv2 with no image-text model** (`scripts/vqa.py`): `python -m scripts.vqa texts`; `sbatch $SLURM_GPU
scripts/slurm/gen_vqa.sh` (questions written on COCO captions, text only); `python -m scripts.vqa textqa`; `python -m
scripts.vqa feats platonic wiki10m-b-imagine2`; the decoder `dec3-vqa-platonic` (`runs.csv`); `python -m scripts.coco_nn`
(the nearest-pair captions); `sbatch $SLURM_GPU scripts/slurm/reason_eval.sh platonic-q3 dec3-vqa-platonic
wiki10m-b-imagine2 10 100 1000 3000 10000 82783`; `sbatch $SLURM_GPU scripts/slurm/vqa_baselines.sh` (text-only readers);
VLMs: `python -m scripts.vqa vlmdata`, then `runs/venv-peft/bin/python -m scripts.vlm_finetune 0 0 --domain vqa --model <model>` out of the box (k 0) and fine-tuned as in
Sec. 4.2; `python -m scripts.vqa table` (`data/vqa.csv`).

**Open questions about simulations** (`scripts/openqa.py`, the blind set): `sbatch $SLURM_GPU scripts/slurm/openqa_gen.sh`;
the decoder `oqab-dec-physics` (`runs.csv`); `python -m scripts.openqa ours physics q3 oqab-dec-physics jepa-physics 10`
(three draws of 10 pairs; on the selected pairs add `10:100 10:101 10:102`); VLMs: `python -m scripts.openqa vlmdata physics`, `gentrain physics`, then `runs/venv-vllm/bin/python scripts/llm_answer.py --pairs
runs/openqa_blind/physics/gen-pairs.json=runs/openqa_blind/physics/gen-pairs-out.json --model openai/gpt-oss-120b
--max-tokens 2048 --full`, `vlmtrain physics`, the
grid of Sec. 4.2 on `physics-oqa`, `python -m scripts.vlm_select tuned physics-oqa`; the chosen configuration on our three
draws: `python -m scripts.openqa matched physics` (it writes `runs/openqa_blind/physics/gen-pairs-m.json`: answer it with
`runs/venv-vllm/bin/python scripts/llm_answer.py --pairs <it>=<it without .json>-out.json --model openai/gpt-oss-120b --max-tokens 2048 --full`
and run it again), `python -m scripts.vlm_select matched physics-oqa` and `sbatch $SLURM_GPU --gres=gpu:8 --cpus-per-task=128 --mem=1600G --time=24:00:00 scripts/slurm/pack.sh
scripts/slurm/tasks/vlm_matched_physics-oqa.txt`; then `sbatch $SLURM_GPU scripts/slurm/openqa_llm_judge.sh` (the
in-context readers, both judges, `data/openqa_blind.csv`). Selected pairs: `python -m scripts.openqa prompts physics
topk:jepa-physics 10:100 10:101 10:102`; for the VLMs, `python -m scripts.physics_images 3000 grid draws`, `python -m
scripts.openqa matched physics 10 100 101 102` (its new round `gen-pairs-m<n>.json` answered as above, then again) and the
lines of `vlm_matched_physics-oqa.txt` with `-m<d>` and `matched-k10-d<d>.parquet` for d = 100, 101, 102 through
`pack.sh`; then `openqa_llm_judge.sh` again (it answers and judges the new files).

**Open questions about one run's dynamics** (`scripts/dynqa.py`): `sbatch $SLURM_GPU scripts/slurm/dynqa_prep.sh eval`, then
`sbatch $SLURM_GPU --gres=gpu:4 scripts/slurm/dynqa_prep.sh corpus`; the decoder `dynqa-dec-slotn3` (`runs.csv`, started
from `oqab-dec-physics`); `sbatch $SLURM_GPU scripts/slurm/dynqa_eval.sh dynqa-dec-slotn3 slotn3`; VLMs:
`sbatch $SLURM_GPU --gres=gpu:8 --cpus-per-task=128 --mem=1600G --time=24:00:00 scripts/slurm/pack.sh scripts/slurm/tasks/vlm_physdyn_zs.txt` and `vlm_physdyn_k10.txt`, `python -m scripts.vlm_select tuned
physdyn-oqa`, `python -m scripts.dynqa matched` (with `runs/dynqa/gen-pairs-m.json` answered as above), `python -m
scripts.vlm_select matched physdyn-oqa` and `sbatch $SLURM_GPU --gres=gpu:8 --cpus-per-task=128 --mem=1600G --time=24:00:00 scripts/slurm/pack.sh scripts/slurm/tasks/vlm_matched_physdyn-oqa.txt`; then `sbatch $SLURM_GPU scripts/slurm/dynqa_llm.sh` (the readers,
both judges, `data/dynqa.csv`). Selected pairs: `python -m scripts.dynqa prompts topk 10:100 10:101 10:102`, `python -m
scripts.dynqa ours slotn3 dynqa-dec-slotn3 jepa-physics 10:100 10:101 10:102` (GPU), `python -m scripts.dynqa matched 10
100 101 102` (answered and run again as above) and the lines of `vlm_matched_physdyn-oqa.txt` with `-m<d>` and
`matched-k10-d<d>.parquet` for d = 100, 101, 102 through `pack.sh`; then `dynqa_llm.sh` again.

## Figures and tables

`sbatch $SLURM_CPU paper/figures.sh` writes the remaining result tables (`data/*.csv`), the LaTeX tables and figure bodies
(`paper/*.tex`) and the figures (`paper/figs/`). The gallery, the teaser and the reasoning examples also read raw inputs
(`runs/domains_raw`, Flickr30k), and the reasoning examples fetch their frames from The Well over HTTP.

| In the paper | Builder | Reads |
|---|---|---|
| fig:teaser | `paper/figures.py` `teaser_bars`, `teaser_training`, `teaser_captions`, `teaser_assets` | `runs/domains/robustness.json` (`draws-tuned`), `data/search.csv`, `data/views_gallery.json`, the level captions `demo-<tab>-k10`, the insect and frog JEPA |
| fig:ceiling | `figures.ceiling` | nothing |
| fig:flickr | `figures.flickr` | `data/flickr.csv` |
| fig:reward_vs_test | `paper/analysis.py search` | `data/flickr.csv`, the runs' `hparams.yaml` |
| fig:pairs | `figures.pairs` | `data/pairs.csv` |
| fig:models | `figures.models` | `data/wit_models.csv` |
| fig:captioner_pairs | `figures.captioner_pairs` | `data/domain_captions.csv`, `data/domain_vlm.csv` |
| tab:pvs | `paper/tables_tex.py pvs` | `data/pvs_rewards.csv`, `data/pvs_stability.csv` |
| tab:views_main | `tables_tex.views_main` | `data/views_gallery.json` |
| fig:vlm_curves | `figures.vlm_curves` | `runs/domains/curves.json`, `data/noinput_floors.json` (`tables_tex.noinput_floors`: `robustness.json` floors, `data/domain_captions.csv`, `data/cxr_findings.csv`) |
| fig:gallery_main | `paper/gallery.py` | `runs/domains/retrieval_ours.json`, `curves.json`, the captions and raw inputs |
| tab:reasoning | `tables_tex.reasoning` | `data/vqa.csv` |
| tab:openqa | `tables_tex.openqa` | `data/openqa_blind.csv`, `data/dynqa.csv` |
| fig:reasoning_examples | `tables_tex.reasoning_examples` | the answers and judgments under `runs/openqa_blind/physics`, `runs/dynqa` and `runs/domains/physics-oqa` |

Written by hand in the paper, with the numbers from the steps above:

- **tab:stable**: Sec. 3.2, step 4.
- **tab:wiki1m**: Sec. 3.3, step 2.
- **tab:captioner**: Sec. 3.3, step 5.
- **fig:incontext**: a TikZ figure; its image (`paper/figs/reasoning/81dac727e86f16e3.png`) is written by
  `tables_tex.reasoning_examples`, and its answers are those of that window in `runs/openqa_blind/physics` (our decoder
  `ours-q3-k10-d0.json`, the reader `answers-topk@gptoss-k10.json`) and `runs/domains/physics-oqa` (the fine-tuned VLM, draw 0).

**Known deviation.** The VLM baselines fine-tune through Hugging Face's `Trainer` (`scripts/vlm_finetune.py`, with its own
resumption after a requeue), not through stable-pretraining's `Manager` as every other training here.

## Tests

`python -m pytest tests` (no GPU, no data): the public API on a synthetic reasoner (`test_api.py`; the base install runs it
alone), the training-free baselines' templates and vote, LeJEPA, the lung-sound scorer, the per-window describer of
simulations, the maps' ridge regression and top-k retrieval with the open-QA grading tables, and the view datasets.
