"""Molecule anchors trained on SMILES only: masked language models (masked mean) and ECFP4 count fingerprints."""

import functools

import torch

from prh import features

#: not ChemBERTa-77M-MLM: its empty BPE merges read "Cl" as "C"
MODELS = {
    "DeepChem/ChemBERTa-100M-MLM",  # MLM on 100M ZINC20 SMILES; 12 layers, 768
    "seyonec/PubChem10M_SMILES_BPE_450k",  # MLM on 10M PubChem SMILES; 6 x 768
    "entropy/roberta_zinc_480m",  # MLM on 480M ZINC SMILES; 14 x 768
    "ecfp4",
}


def canonical(smiles):
    from rdkit import Chem

    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


@functools.cache
def _net(name):
    from transformers import AutoModel, AutoTokenizer

    net = AutoModel.from_pretrained(name, add_pooling_layer=False).eval().to(features.DEVICE)
    return AutoTokenizer.from_pretrained(name), net


@torch.no_grad()
def embed(name, smiles, batch=128):
    """``[N, d]`` features of SMILES strings by ``name`` of :data:`MODELS`."""
    smiles = [canonical(s) for s in smiles]
    if name == "ecfp4":
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        return torch.tensor([gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]).float()
    tok, net = _net(name)
    out, length = [], net.config.max_position_embeddings - 2  # positions start after the padding index
    for i in range(0, len(smiles), batch):
        x = tok(smiles[i : i + batch], padding=True, truncation=True, max_length=length, return_tensors="pt")
        x = {k: v.to(features.DEVICE) for k, v in x.items() if k in ("input_ids", "attention_mask")}
        out.append(features._mean(net(**x).last_hidden_state, x["attention_mask"]).cpu())
    return torch.cat(out)
