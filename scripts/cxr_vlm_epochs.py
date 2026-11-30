"""Print "<model> <k> <epochs> <best epoch>" per VLM fine-tuned on X-rays, the epoch chosen by CheXbert macro-F1."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from platonic import chexbert  # noqa: E402

ABNORMAL = [c for c in chexbert.CONDITIONS if c != "No Finding"]
ref = None
for d in sorted((ROOT / "runs/vlm_ft").glob("*cxr-k*")):
    m = re.fullmatch(r"(?:(qwen3\.8-27b|gemma-4-31b)-)?cxr-k(\d+)", d.name)
    if not m:
        continue
    scores = {}
    for f in sorted(d.glob("val-e*.json")):
        g = json.loads(f.read_text())["generations"]
        if ref is None:
            ref = chexbert.label([x["refs"][0] for x in g])
        _, macro, _ = chexbert.f1(chexbert.label([x["pred"] for x in g]), ref, ABNORMAL, 3)
        scores[int(f.stem.split("-e")[1])] = round(macro, 4)
    if scores:
        best = max(scores, key=lambda e: (scores[e], -e))
        print(m[1] or "qwen2.5-vl-7b", m[2], len(scores), best, scores, flush=True)
