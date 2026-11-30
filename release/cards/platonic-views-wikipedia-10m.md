---
license: cc-by-sa-4.0
language: en
task_categories: [feature-extraction, sentence-similarity]
size_categories: [10M<n<100M]
tags: [synthetic, platonic-views, wikipedia, jepa, self-supervised, vision-language]
pretty_name: Platonic Views of Wikipedia (10M sentences)
configs:
  - config_name: default
    data_files: data/train-*.parquet
---

# Platonic Views of Wikipedia (10M sentences)

This dataset holds 10,000,000 English Wikipedia sentences, each with two descriptions of a photograph that could
illustrate it, written by a text-only language model, Qwen2.5-7B-Instruct, from the sentence alone. No image was
involved in any step. These descriptions are the *Platonic views* of *Platonic Reasoning: Open-World Multimodal
Reasoning Without Training on Paired Data* (Balestriero and LeCun, 2026): positives that make a text JEPA align with a
frozen image encoder it never saw. The Platonic JEPAs of the paper (`galilai-group/platonic-jepa-wiki-bert-l`, and
`text_jepa/` of `galilai-group/platonic-captioner-photo`) were trained on these rows.

[Code](https://github.com/galilai-group/platonic-reasoning) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning) · [All models](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · Paper: arXiv, coming soon

## Fields

| column | content |
|---|---|
| `org_caption` | the Wikipedia sentence (8 to 60 words); the name is inherited from the generation code, it is not a caption |
| `alt_gen0`, `alt_gen1` | two independent samples (different seeds) of the "imagine a photograph that illustrates this sentence" prompt (vLLM, bf16, temperature 0.9, top-p 0.95, at most 80 new tokens); 49 words on average; empty if the cleaned view has fewer than five words |

There are 40 parquet shards of 250,000 rows each, 4.34 GB in total, with a single `train` split.

```python
from datasets import load_dataset
ds = load_dataset("galilai-group/platonic-views-wikipedia-10m", split="train", streaming=True)
print(next(iter(ds)))
```

## How it was built

1. Articles of English Wikipedia, November 2023 dump, were split into sentences, keeping those of 8 to 60 words.
2. Every sentence matching a WIT-1024 caption, by normalized text or by its first eight words, was removed. WIT-1024 is
   the benchmark of the Platonic Representation Hypothesis.
3. Each sentence was rewritten twice with the same prompt, in two vLLM runs with different seeds: *Imagine a photograph
   that could illustrate this sentence from an encyclopedia: "{sentence}". Describe that photograph in one or two
   sentences, as if you were looking at it: the main subject, what it looks like (colors, materials, shapes), what is
   happening, and the setting or background. Do not hedge. Reply with the description only.*
4. Each view was cleaned: an opening hedge ("The image shows ...") was removed, text after a drift into Chinese or
   Japanese was cut (2% of samples), and a view left with fewer than five words was emptied.

## Intended use

- Pretraining text encoders whose geometry aligns with self-supervised vision models, without images.
- Studying what a text-only language model "imagines" about a sentence, and the biases of those descriptions.
- Baselines: the same sentences without the views (`org_caption` alone) are the paper's bad-view and next-token
  controls.

## Limitations

- The views are synthetic and unverified. They invent visual details (colours, layouts, people) that the sentence does
  not support, and they carry the generator's biases. Do not use them as factual statements about the sentence's
  subject.
- English only, encyclopedic register. In shard 7 (250,000 rows), 0.18% of views are empty, and about 20% end without
  final punctuation: generation stopped at the 80-token limit. Those views were trained on as they are.

## Licences

- Sentences: English Wikipedia (CC BY-SA 4.0; attribution: Wikipedia contributors). Views: generated with
  Qwen2.5-7B-Instruct (Apache 2.0, which places no restriction on outputs). This derived dataset keeps CC BY-SA 4.0:
  attribute Wikipedia and share alike.
- No restricted or credentialed data. The text has not been filtered for personal information beyond what Wikipedia's
  editorial policies remove.

## Citation

```bibtex
@article{balestriero2026platonicreasoning,
  title  = {Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026},
  note   = {arXiv preprint}
}
```
