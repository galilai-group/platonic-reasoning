"""CheXbert (Smit et al. 2020), the radiology-report labeler of the clinical-efficacy metric.

    python -m platonic.chexbert "There is a large right pleural effusion." "No pneumothorax."   # smoke test
"""

import functools
import sys

import torch

CONDITIONS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
              "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
              "Support Devices", "No Finding"]  # fmt: skip
FIVE = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]  # the usual 5-observation subset


@functools.cache
def _model():
    from huggingface_hub import hf_hub_download
    from transformers import BertConfig, BertModel, BertTokenizer

    class Labeler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel(BertConfig.from_pretrained("bert-base-uncased"), add_pooling_layer=True)
            self.linear_heads = torch.nn.ModuleList([torch.nn.Linear(768, 4) for _ in range(13)] + [torch.nn.Linear(768, 2)])

        def forward(self, ids, mask):
            cls = self.bert(ids, attention_mask=mask)[0][:, 0]
            return torch.stack([h(cls).argmax(1) for h in self.linear_heads], 1)

    net = Labeler()
    sd = torch.load(hf_hub_download("StanfordAIMI/RRG_scorers", "chexbert.pth"), map_location="cpu")["model_state_dict"]
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.eval().to(device), BertTokenizer.from_pretrained("bert-base-uncased"), device


@torch.no_grad()
def label(reports, batch_size=64):
    """Labels ``[N, 14]`` (0 blank, 1 positive, 2 negative, 3 uncertain) of each report, in :data:`CONDITIONS` order."""
    net, tok, device = _model()
    out = []
    for i in range(0, len(reports), batch_size):
        texts = [" ".join(str(r).replace("\n", " ").split()) for r in reports[i : i + batch_size]]
        x = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out.append(net(x["input_ids"], x["attention_mask"]).cpu())
    return torch.cat(out)


def f1(pred, ref, conditions=CONDITIONS, min_support=0):
    """Micro-F1 and macro-F1 of positive mentions (observations with ``min_support`` positives), and that count."""
    idx = [CONDITIONS.index(c) for c in conditions]
    p, r = pred[:, idx] == 1, ref[:, idx] == 1
    tp, fp, fn = (p & r).sum(0), (p & ~r).sum(0), (~p & r).sum(0)
    keep = r.sum(0) >= max(min_support, 1)
    per = (2 * tp / (2 * tp + fp + fn).clamp(min=1)).float()
    micro = float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()).clamp(min=1))
    return micro, float(per[keep].mean()), int(keep.sum())


if __name__ == "__main__":
    for t, y in zip(sys.argv[1:], label(sys.argv[1:]).tolist()):
        print(t, {c: "-+-?"[v] if v else "" for c, v in zip(CONDITIONS, y) if v})
