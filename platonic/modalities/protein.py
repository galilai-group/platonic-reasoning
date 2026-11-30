"""Protein anchors trained on amino-acid sequences only: masked mean of the last hidden states over residues.

Token ids come from the vocabularies directly (one token per residue); sequences are cut at :data:`MAX_RESIDUES`."""

import functools

import torch

from prh import features

MODELS = {
    "facebook/esm2_t33_650M_UR50D": torch.float16,  # ESM-2 (Lin et al. 2023): MLM on UniRef50/90 sequences; 33 x 1280
    "facebook/esm2_t36_3B_UR50D": torch.float16,  # same recipe; 36 x 2560
    "Rostlab/prot_t5_xl_half_uniref50-enc": torch.float16,  # ProtT5-XL-U50 encoder (Elnaggar et al. 2022), fp16 release
    "ElnaggarLab/ankh-large": torch.bfloat16,  # Ankh (Elnaggar et al. 2023): T5 span denoising on UniRef50; 48 x 1536
}
MAX_RESIDUES = 1022


@functools.cache
def _net(name):
    """The encoder, its residue -> id vocabulary, and the ids around a sequence."""
    from transformers import AutoModel, AutoTokenizer, T5EncoderModel

    torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA fails on some GPUs
    if "esm2" in name:
        net = AutoModel.from_pretrained(name, add_pooling_layer=False, dtype=MODELS[name])
        vocab = AutoTokenizer.from_pretrained(name).get_vocab()
        pre, post = [vocab["<cls>"]], [vocab["<eos>"]]
    else:
        net = T5EncoderModel.from_pretrained(name, dtype=MODELS[name])
        if "prot_t5" in name:  # sentencepiece pieces "▁A", ...
            from huggingface_hub import hf_hub_download
            from transformers.utils import sentencepiece_model_pb2_new as pb

            spm = pb.ModelProto.FromString(open(hf_hub_download(name, "spiece.model"), "rb").read())
            vocab = {p.piece.lstrip("▁"): i for i, p in enumerate(spm.pieces)}
            vocab |= {c: vocab["X"] for c in "UZOB"}  # its authors map the rare residues to X
        else:
            vocab = AutoTokenizer.from_pretrained(name).get_vocab()
        pre, post = [], [vocab["</s>"]]
    return net.eval().to(features.DEVICE), vocab, pre, post


@torch.no_grad()
def embed(name, sequences, tokens=16_384):
    """``[N, d]`` features of amino-acid sequences by ``name`` of :data:`MODELS`, batched by length."""
    net, vocab, pre, post = _net(name)
    res = [[vocab.get(c, vocab["<unk>"]) for c in s[:MAX_RESIDUES]] for s in sequences]
    order, out, i = sorted(range(len(res)), key=lambda k: -len(res[k])), [None] * len(res), 0
    while i < len(order):
        batch = order[i : i + max(1, tokens // (len(res[order[i]]) + len(pre) + len(post)))]
        width = len(res[batch[0]]) + len(pre) + len(post)
        x, keep = torch.full((len(batch), width), vocab["<pad>"]), torch.zeros(len(batch), width, dtype=torch.long)
        for j, k in enumerate(batch):
            x[j, : len(pre) + len(res[k]) + len(post)] = torch.tensor(pre + res[k] + post)
            keep[j, len(pre) : len(pre) + len(res[k])] = 1  # residues only
        h = net(input_ids=x.to(features.DEVICE), attention_mask=(x != vocab["<pad>"]).long().to(features.DEVICE))
        f = features._mean(h.last_hidden_state, keep.to(features.DEVICE)).cpu()
        for j, k in enumerate(batch):
            out[k] = f[j]
        i += len(batch)
    return torch.stack(out)
