# Using the models

[Back to the README](../README.md) · [Reproducing the paper](REPRODUCE.md) · [Model cards](../release/cards/) ·
[Models on Hugging Face](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning)

## Install

```bash
pip install "platonic-reasoning @ git+https://github.com/galilai-group/platonic-reasoning"            # base
pip install "platonic-reasoning[physics] @ git+https://github.com/galilai-group/platonic-reasoning"   # with an extra
```

The base install (numpy, safetensors, pyarrow, huggingface_hub) runs the reasoner from features: its hypotheses, its
prompts, and answers through any OpenAI-compatible endpoint. The extras add what raw inputs and the other models need:

| extra | for | adds |
|---|---|---|
| `anchors` | `embed(...)` of raw inputs: each domain's frozen anchor and preprocessing ([`platonic/modalities/`](../platonic/modalities/)) | torch, torchvision, torchaudio, transformers, timm, pandas, scipy, pillow, [prh-proof](https://github.com/galilai-group/prh-proof) |
| `physics` | Walrus, the anchor of The Well's simulations | `anchors`, hydra-core, omegaconf, einops, h5py; then `pip install --no-deps "walrus @ git+https://github.com/PolymathicAI/walrus@73f2cf6" "the_well @ git+https://github.com/PolymathicAI/the_well@aac88c0"` (walrus pins torch 2.5.1, so the paper installed both without their dependencies) |
| `captioners` | `PlatonicCaptioner` (photographs) | `anchors` |
| `decoders` | `PlatonicDecoder` (VQA) | torch, transformers, prh-proof |
| `paper` | training and every script of the paper ([REPRODUCE.md](REPRODUCE.md)) | `anchors`, [stable-pretraining](https://github.com/galilai-group/stable-pretraining), lightning, the paper's versions |
| `vllm`, `peft`, `dev` | the separate environments of [`scripts/ENVIRONMENTS.md`](../scripts/ENVIRONMENTS.md), and the tests | |

## Loading

Every model loads from a Hugging Face repo id or a local folder. `platonic_reasoning.from_pretrained(name)` reads the
`kind` of the repo's `config.json` and returns the matching class:

| kind | class | repos |
|---|---|---|
| `reasoner` | `PlatonicReasoner` | [`platonic-reasoner-physics`](https://huggingface.co/galilai-group/platonic-reasoner-physics) |
| `captioner` | `PlatonicCaptioner` | [`platonic-captioner-photo`](https://huggingface.co/galilai-group/platonic-captioner-photo) |
| `decoder` | `PlatonicDecoder` | [`platonic-decoder-vqa`](https://huggingface.co/galilai-group/platonic-decoder-vqa) |
| `jepa` | `PlatonicJEPA` | [`platonic-jepa-wiki-bert-l`](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l) |

The photo search, [`platonic-search-photo`](https://huggingface.co/galilai-group/platonic-search-photo), ships its own
loader (see [Photo search](#photo-search)).


## Reasoner

```python
from platonic_reasoning import PlatonicReasoner, OpenAIChat

r = PlatonicReasoner.from_pretrained("galilai-group/platonic-reasoner-physics")   # jepa=True also fetches the text encoder
a = r.embed(["window.npy"])           # Walrus features [N, 1408]; window.json beside it; extra [physics], GPU advised
h = r.hypotheses(a[0])                # [(description, cosine)] x 5 through the map fitted on 100 pairs, nearest first
r.prompt("Which physical system is this?", h)        # what the reasoner reads
r.ask("Which physical system is this?", hypotheses=h, client=OpenAIChat(base_url="http://localhost:8000/v1"))
r.add_texts(["Your own description."])               # grow the corpus through the shipped JEPA (transformers)
```

- `hypotheses(features, n=None, pairs=None)` (`n=None`: the 5 of `config.json`): one list for one input `[1408]`, a list of lists for `[N, 1408]` (numpy or
  torch). The maps and corpus are float64; the hypotheses and prompts equal the paper's on all 742 inputs of the
  blind question set.
- `ask(question, features=None, *, hypotheses=None, client=None, pairs=None, n=None, **params)` sends the paper's
  chat (`config.json` `reasoner`: system message, greedy, up to 2,048 tokens; `params` override) to `client`: an
  `OpenAIChat` (defaults: `$OPENAI_BASE_URL`, else the Hugging Face router; `$OPENAI_API_KEY` or `$HF_TOKEN`;
  `$PLATONIC_REASONER_MODEL`, else `openai/gpt-oss-120b`), an `openai.OpenAI` client, or any `messages -> str`.
- `embed(inputs)` runs the domain's anchor through the `platonic` package; `embed_simulation(window, fields, bcs)`
  embeds one window (a path or a raw array) with Walrus's own preprocessing and no `platonic` package.
- The model repo also ships this module alone (`platonic_reasoning.py`, standard library plus numpy, safetensors,
  pyarrow), for use without installing the package.

## Photo captioner

```python
from platonic_reasoning import PlatonicCaptioner

cap = PlatonicCaptioner.from_pretrained("galilai-group/platonic-captioner-photo")   # decoder weights in bf16, about 15 GB
cap.caption(["photo.jpg"])                   # [[(caption, None)]]: PIL images or paths
a = cap.embed(["photo.jpg"]); cap(a)         # the same in two steps
```

The captioner ships one map, the rotation fitted on all 82,783 COCO training pairs (`rotation.safetensors`).
`cap.config["score"]` gives its headline score (3 beams and 128 samples, as `caption` decodes), and
`cap.config["levels"]` its validation and test scores with 3 beams and 32 samples.

## Question-answering decoders

```python
import json, PIL.Image, platonic_reasoning as pr
from huggingface_hub import snapshot_download

photo = snapshot_download("galilai-group/platonic-captioner-photo", allow_patterns=["config.json", "rotation.safetensors"])
rot, anchor = pr.load_map(f"{photo}/rotation.safetensors"), json.load(open(f"{photo}/config.json"))["anchor"]
z = rot(pr.embed(anchor, [PIL.Image.open("photo.jpg")]).double())   # the photo in the Platonic JEPA's space
dec = pr.PlatonicDecoder.from_pretrained("galilai-group/platonic-decoder-vqa")
dec.answer(["What color is the bus?"], z)
```

Only the photo captioner's rotation and config are downloaded, not its decoder. Greedy answers after the training
prompt `Question: {question} Answer:`.

## Platonic JEPA

```python
from platonic_reasoning import PlatonicJEPA

jepa = PlatonicJEPA.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l")
jepa.embed(["A dog runs along the beach."])   # [CLS] of the last layer, 64 tokens; center=True subtracts the MTEB mean
```

The repo is a plain `BertModel` checkpoint, so `transformers.AutoModel` reads it too. `PlatonicJEPA` needs torch
and transformers (the extra `decoders` or `anchors`).

## Episodic memory

```python
from platonic_reasoning import EpisodicMemory, PlatonicJEPA, OpenAIChat

jepa = PlatonicJEPA.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l")
mem = EpisodicMemory(jepa)
mem.add("Run 1 used dt=0.01 on a 128x128 grid.", timestamp="2026-01-10")
mem.add("Updated Run 1 to dt=0.005 after stability checks.", timestamp="2026-02-14")
hits = mem.retrieve("What timestep does Run 1 use?")         # [(MemoryEntry, score), ...], oldest to newest
mem.ask("What timestep does Run 1 use?", entries=hits, client=OpenAIChat(base_url="http://localhost:8000/v1"))
mem.save("my_memory")                                        # config.json + embeddings.safetensors
```

`EpisodicMemory` pairs centered `PlatonicJEPA` (or `PlatonicReasoner`, custom callable, or precomputed) vectors with
lexical BM25 scoring, chronological ordering (`oldest -> newest`) for state updates, and relevance-gated abstention
(`retrieve` returns `[]` when nothing passes the threshold). It also works in the base install without torch (using
precomputed vectors or text-only BM25).

## Photo search

```python
from huggingface_hub import snapshot_download
import sys, PIL.Image

folder = snapshot_download("galilai-group/platonic-search-photo")
sys.path.insert(0, folder)
from platonic_search import PhotoSearch                       # the repo's own loader (torch, timm, transformers)

s = PhotoSearch(folder).index([PIL.Image.open(p).convert("RGB") for p in paths])   # GPU recommended
s.search("a black dog on the grass", k=5)                     # [(photo index, score), ...]
```
