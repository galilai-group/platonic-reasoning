#!/bin/bash
# Every table and figure of the main paper from the results the scripts wrote under runs/ (docs/REPRODUCE.md, Figures
# and tables): the result tables (data/*.csv), the analyses, the LaTeX tables and figure bodies (paper/*.tex), then the
# figures (paper/figs/). The gallery and the teaser also draw raw inputs (runs/domains_raw, Flickr30k). CPU job:
#   sbatch $SLURM_CPU --cpus-per-task=16 --mem=48G --time=2:00:00 -o runs/logs/%x-%j.out paper/figures.sh
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
PY=${PY:-python}
mkdir -p paper/figs figs data
$PY -m paper.tables pvs_rewards pvs_stability domain_captions domain_vlm cxr_findings sts coco_transfer wit_models || echo "TABLES FAILED"
$PY -m paper.analysis gallery || echo "VIEWS GALLERY FAILED"
$PY -m paper.analysis search && cp figs/reward_vs_test.pdf paper/figs/ || echo "SEARCH FAILED"
$PY -m paper.tables_tex || echo "LATEX TABLES FAILED"
$PY -m paper.figures paper/figs || echo "FIGURES FAILED"
$PY -m paper.gallery || echo "GALLERY FAILED"
