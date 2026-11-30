Python environments of this repository. The main environment is Python 3.11 with `pip install -e ".[paper,dev]"`
(the paper's runs used torch 2.11, lightning 2.6.1, transformers 5.4.0, numpy 2.4.6, pandas 3.0.2), with
stable-pretraining and prh-proof (pyproject.toml). The others are `python -m venv --system-site-packages` over it unless
stated, under runs/:
  runs/venv-vllm:     a venv WITHOUT the main environment's packages: pip install vllm==0.11.0 (torch 2.8.0,
                      transformers 4.57.1). The text-only readers and judges (scripts/llm_answer.py) and the view and
                      question writers (platonic/generate.py with VIEWS_ENGINE=vllm, scripts/slurm/gen_node.sh).
  runs/venv-peft:     pip install --no-deps peft==0.21.2 accelerate==1.14.0. The VLM fine-tunes (scripts/vlm_finetune.py)
                      and the Qwen3.8-27B judge and reader (scripts/llm_answer_hf.py).
  runs/venv-llm:      as runs/venv-peft, with transformers==5.20.2. The Gemma-4 and Qwen3-Omni fine-tunes, and the
                      language models of fig:models (scripts/slurm/new_llms.sh, scripts/lmeval.py).
  runs/vlm_venv:      a venv WITHOUT the main environment's packages, runs/venv-vllm's site-packages added by a .pth
                      file, and pycocoevalcap==1.2 pycocotools==2.0.11 pandas pyarrow. The VLMs out of the box
                      (scripts/vlm_baselines.py, scripts/slurm/vlm_submit.sh).
  runs/pairfree_venv: pip install --no-deps pylibmgm==1.1.2
                      "unpaired-rosetta @ git+https://github.com/dominik-schnaus/unpaired-rosetta@fdfad84ea488f29702a61a455be71622c4ff5d49"
                      The zero-pair and anchored maps (platonic/domain.py zeropair).
  runs/pylib:         pip install --target runs/pylib pycocoevalcap==1.2 pycocotools==2.0.11 numpy==2.4.6 (caption
                      scores; java on PATH or $JAVA_HOME for METEOR).
The anchors of some domains read their authors' code from isolated venvs, created as their READMEs give:
runs/walrus_venv (physics), runs/eeg_venv (eeg), runs/lungsound_venv (lungsound), runs/astropt_venv (galaxy).
