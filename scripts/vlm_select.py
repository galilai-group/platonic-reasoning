"""The VLM baselines' configuration and epoch, chosen on validation across tags; only the chosen one is tested.

Writes ``runs/domains/<bench>/vlm_choice-<arm>.json`` and the missing test commands to
``runs/vlm_select_<arm>_todo.txt``.

    python -m scripts.vlm_select <arm> [bench ...]
    python -m scripts.vlm_select matched <bench> ...   # the chosen ones on our own pairs, per draw (pack.sh task files)
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # vlm_finetune's paths are relative to the repository
from scripts.vlm_finetune import DATA, OUT, RUNS, select  # noqa: E402

EPOCHS = {10: 20, 30: 20, 100: 10, 300: 10, 1000: 6, 3000: 4, 2063: 5, 2488: 4}  # the original recipe's epochs, per k
VENV = {"qwen3.8-27b": "venv-peft", "gemma-4-31b": "venv-llm", "qwen3-omni-30b": "venv-llm", "gemma-4-12b": "venv-llm"}
ARMS = {"tuned": ["", "v2lr1e-4", "v2lr3e-4"]}


def lr_of(tag):
    return float(re.search(r"lr([0-9.e-]+?)(?:-d\d+)?$", tag)[1]) if tag else 1e-4


def mult(tag):
    """Epochs of a configuration relative to the original recipe: twice for v2, four times for v3."""
    return 4 if tag.startswith("v3") else 1 if not tag or tag.startswith("v1") else 2


def evals(tag, k):
    """The validated epochs of a configuration."""
    e = mult(tag) * EPOCHS[k]
    n = 1 if mult(tag) == 1 or e < 20 else 2 if e < 80 else 4
    return [x for x in range(1, e + 1) if x % n == 0 or x == e]


def config(tag, k):
    """vlm_finetune arguments of a tagged configuration."""
    e, draw, lr = mult(tag) * EPOCHS[k], re.search(r"-d(\d+)$", tag), re.search(r"lr([0-9.e-]+?)(?:-d\d+)?$", tag)[1]
    vis, every = ("", 1) if tag.startswith("v1") else (" --vision", 1 if e < 20 else 2 if e < 80 else 4)
    return f"{k} {e}{vis} --lr {lr} --tag {tag} --eval-every {every}" + (f" --draw {draw[1]}" if draw else "")


def complete(bench, model, k, tag):
    """Whether every validation of the configuration is done."""
    d = OUT / f"{model}-{bench}-k{k}{'-' + tag if tag else ''}"
    if not tag:
        return any((RUNS / bench).glob(f"vlm-{model}-ft-k{k}-e*-ft.json"))
    return all((d / f"val-e{e}.json").exists() for e in evals(tag, k))


def candidates(bench, model, k, tags):
    out = {}
    for t in tags:
        d = OUT / f"{model}-{bench}-k{k}{'-' + t if t else ''}"
        for f in d.glob("val-e*.json"):
            out[t, int(f.stem.split("-e")[1])] = select(bench, json.loads(f.read_text()))
    return out


def matched(benches, k=10):
    """Task files re-running each chosen configuration on the maps' own pairs, one run per draw d = 0, 1, 2."""
    for bench in benches:
        lines = [f"# VLMs fine-tuned on our own pairs, draws 0-2 (scripts/vlm_select.py matched, from runs/domains/{bench}/vlm_choice-tuned.json)"]
        for model, c in json.loads((RUNS / bench / "vlm_choice-tuned.json").read_text()).items():
            if str(k) not in c:
                continue
            tag, e = c[str(k)]["tag"], c[str(k)]["epoch"]
            for d in (0, 1, 2):
                args = re.sub(r"--eval-every \d+", f"--eval-every {e}", config(tag, k)).replace(f"--tag {tag}", f"--tag {tag}-m{d}")
                lines.append(f"{VENV[model]}|{args} --domain {bench} --model {model} --epoch {e} --pairs-table {DATA}/{bench}-train/matched-k{k}-d{d}.parquet")
        name = f"vlm_matched_{bench}" + ("" if k == 10 else f"_k{k}")
        (ROOT / f"scripts/slurm/tasks/{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{bench}: {len(lines) - 1} runs -> scripts/slurm/tasks/{name}.txt", flush=True)


def main(arm, benches):
    if arm == "matched":
        return matched(benches)
    todo = []
    for bench in benches:
        choice = {}
        for model in VENV:
            ks = sorted({int(m[1]) for d in OUT.glob(f"{model}-{bench}-k*") if (m := re.fullmatch(rf"{re.escape(model)}-{re.escape(bench)}-k(\d+)(?:-.*)?", d.name))})
            for k in ks:
                tags = ARMS.get(arm) or sorted({d.name.split(f"-k{k}-", 1)[1] for d in OUT.glob(f"{model}-{bench}-k{k}-*-d*")})
                if arm == "tuned" and ((DATA / bench / "prompt.txt").exists() or bench == "vqa" or bench.endswith("-oqa")):  # original recipe tagged v1lr1e-4
                    tags = ["v1lr1e-4"] + tags[1:]
                if arm == "tuned":
                    tags = tags + sorted(d.name.split(f"-k{k}-", 1)[1] for d in OUT.glob(f"{model}-{bench}-k{k}-v3lr*"))
                if not all(complete(bench, model, k, t) for t in tags):
                    print(f"{bench} {model} k={k}: not every configuration validated yet, skipped", flush=True)
                    continue
                c = candidates(bench, model, k, tags)
                if not c:
                    continue
                for t in sorted({t for t, _ in c}) if arm == "draws" else [None]:  # draws: one choice per draw
                    sub = {key: v for key, v in c.items() if t is None or key[0] == t}
                    (tag, epoch), val = max(sub.items(), key=lambda kv: (kv[1], not kv[0][0] or kv[0][0].startswith("v1"), -lr_of(kv[0][0]), -kv[0][1]))
                    name = f"{model}-{tag or 'ft'}-k{k}-e{epoch}"
                    test = RUNS / bench / f"vlm-{name}-ft.json"
                    choice.setdefault(model, {})[f"{k}" if t is None else f"{k}/{t}"] = {"tag": tag, "epoch": epoch, "val": val, "test": str(test), "tested": test.exists()}
                    print(f"{bench} {model} k={k}{'' if t is None else ' ' + t}: {tag or 'original'} e{epoch} val {val:.4f}{'' if test.exists() else '  (to test)'}", flush=True)
                    if not test.exists():
                        todo.append(f"{VENV[model]}|{config(tag, k)} --domain {bench} --model {model} --epoch {epoch}")
        (RUNS / bench / f"vlm_choice-{arm}.json").write_text(json.dumps(choice, indent=1))
    (ROOT / f"runs/vlm_select_{arm}_todo.txt").write_text("\n".join(todo) + "\n")
    print(f"{len(todo)} tests to run -> runs/vlm_select_{arm}_todo.txt", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["physics-imglast"])
