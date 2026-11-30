# Domain `protein`: protein (amino-acid sequence) <-> function description (Prot2Text)

No sequence-text pair is used for training: the text corpus and the sequence pool come from disjoint halves (by
protein group) of the Prot2Text training proteins, and the validation and test pairs are only used for choosing and
scoring. Raw data live in `runs/domains_raw/protein/prot2text/` (`RAW` below).

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 21,270 | `text`, `n_proteins` | distinct descriptions of train half A (124,157 proteins), minus the 743 equal to a test or val description; text only. `n_proteins` = how many half-A proteins carry it |
| `text_shared.parquet` | 743 | `text`, `n_proteins` | the half-A descriptions equal to a test or val description, held out of `text.parquet` |
| `images.parquet` | 124,158 | `path`, `accession` | proteins of train half B: `path` = amino-acid sequence (no description attached) |
| `test.parquet` | 4,203 | `path`, `captions`, `accession`, `name` | the whole Prot2Text test split; `captions` = [its one description] |
| `val.parquet` | 300 | same as test | 300 proteins of the Prot2Text validation split (numpy `default_rng(0)`) |
| `modality.txt` | | | `protein` (the word that fills the generic view prompts) |
| `scripts/build.py` | | | builds this folder from `RAW` |

The build also writes `stats.json` with its counts and overlap checks. Proteins are amino-acid sequences in the `path`
column (one-letter codes, the 20 standard residues only: no U, Z, O, B or X in any table), so `platonic/domain.py`
needs no other input type: its `_embed` sends anchors named in `platonic.modalities.protein.MODELS` to
`platonic/modalities/protein.py`. Sizes: images 45 MB, test 2.5 MB, text 2.9 MB, val 0.2 MB.

## Splits and leakage

Prot2Text's own train, validation and test splits (248,315 / 4,172 / 4,203 proteins; the numbers of arXiv v2 and v3,
v1 differs) are kept. They were made with CD-HIT at 40% identity ("maximum similarity threshold between the (train,
validation test) sets used in the CD-HIT algorithm is 40%"; the dataset card says "within each set", and the cluster
assignment is not released). This is not a strict 40% wall: Prot2Text's Fig. 2 bins test proteins by BLAST identity to
train, and STELLA (arXiv 2506.03800, Table 5) finds 875 test proteins in Foldseek clusters with at least 20 training
members. No accession and no sequence is shared by two of train, val and test. Prot2Text's preprocessing: Swiss-Prot
2022_04 entries with name, sequence, AlphaFoldDB id, taxon and text; duplicate sequences and "(By Similarity)" texts
removed, PubMed references stripped.

Train halves. The release ships no cluster ids and no sequence clustering is run, so the halves are split by a group
proxy: proteins are joined (connected components) when they share the Swiss-Prot entry-name mnemonic (the part before
`_`: RPOB_ECOLI and RPOB_BACSU are the same protein in two species, i.e. orthologs) or the same description. This gives
31,779 groups (the largest has 14,079 proteins, joined through shared templated descriptions). The training proteins
are sorted by accession, the groups are visited in a `default_rng(0)` order, and each is added to half A unless A would
pass half the proteins: A 124,157 / B 124,158. No accession, mnemonic or description is shared by A and B; homologs with
different mnemonics and different descriptions can still sit in both halves.

Text versus test. The descriptions are templated UniProt "Function" texts shared across protein families, and the
official split (by sequence identity) does not separate texts: 2,170 of the 4,203 test proteins have their exact
description on some training protein (969 of them in half A, 1,201 in half B, where it is hidden). As for ChEBI-20,
`text.parquet` excludes the 743 distinct half-A descriptions equal to a test or validation description; they are kept
in `text_shared.parquet`, and adding it to the corpus (one `pd.concat`) restores the official training text of half A.
1,077 (A) and 1,373 (B) test proteins share an entry mnemonic with a training protein (orthologs below 40% identity).
No pool sequence equals a test or validation sequence.

Text: Swiss-Prot (UniProtKB 2022_04) "Function" comments as released by Prot2Text (evidence tags removed by the
authors), whitespace-normalized here. They average 44.7 words per distinct corpus description and 36.8 per test
reference (maximum 622). They are templated ("Catalyzes ...", "Component of ...", "Binds to the 23S rRNA."); much is
family-level and recoverable from homology, while some (regulation, localization, interactions) is not.

Long sequences: the anchor reads the first 1,022 residues (286 test, 18 val and 2,918 pool sequences are longer; the
longest has 2,753 residues in the pool and 2,667 in test). Nothing is excluded from the tables.

## Source and licence

Prot2Text-Data (Abdine, Chatzianastasis, Bouyioukos, Vazirgiannis, "Prot2Text: Multimodal Protein's Function
Generation with GNNs and Transformers", AAAI 2024, arXiv 2307.14367), Hugging Face dataset `habdine/Prot2Text-Data`
revision 96122499290b40ab9e0c3094164127961d2a015c, not gated, 132 MB. Licence of the release: CC BY-NC 4.0 (dataset
card); the underlying Swiss-Prot entries are CC BY 4.0 (UniProt). Research use only. Files:
`train-00000-of-00001.parquet` sha256 a0e65b8819b7dc789d292e3e6726d49003795b4db0c2a876ac825f89c5237277,
`validation-00000-of-00001.parquet` 1d1ba4ac73a92ebfdd8c24c5bdcadab45205edefcbf08a335d8a26e70c1e61d2,
`test-00000-of-00001.parquet` 987ec49c98177ca93a76d586bc88481a8e9a1bba6e9a1b44e60d236954dd21b2 (columns accession,
name, Full Name, taxon, sequence, function, AlphaFoldDB; `Full Name` and `taxon` are not copied to any table).

## Download and build

From the repository root (CPU, about 20 s for the build):

```bash
RAW=$PWD/runs/domains_raw/protein/prot2text; mkdir -p $RAW
python -I -c "from huggingface_hub import snapshot_download as s; s('habdine/Prot2Text-Data', repo_type='dataset', revision='96122499290b40ab9e0c3094164127961d2a015c', local_dir='$RAW')"
python -I data/domains/protein/scripts/build.py $RAW/data data/domains/protein
```

Anchor features are computed on a GPU and cached by `platonic/domain.py` on first use
(`runs/domains/protein/anchor-<anchor>.pt` for the validation then test rows, `pool-<anchor>-20000.pt` for the pool).
Download the anchor weights beforehand if jobs run offline.

## Metric

The domain enters the paper through the Platonic View Search table. Its score is the search's reward: the R@1 over
the distinct texts through one rotation fitted on half of the validation pairs and scored on the other half, averaged
over five random halvings, with mutual 10-NN breaking ties (`python -m platonic.domain reward protein ...`);
`python -m platonic.domain align` reports mutual 10-NN, R@1 and R@5 on the test pairs.

## Anchor

`facebook/esm2_t33_650M_UR50D`: ESM-2 650M (Lin et al., "Evolutionary-scale prediction of atomic-level protein
structure with a language model", Science 379, 2023; bioRxiv 10.1101/2022.07.20.500902), Hugging Face revision
08e4846e537177426273712802403f7ba8261b6c, MIT licence, 2.6 GB. It is also the sequence encoder of the supervised
Prot2Text-LARGE, so a comparison with that model isolates the use of pairs.

It never saw text. It is trained from scratch by masked language modelling on protein sequences only: UniRef50
(September 2021), each sampled UniRef50 cluster replaced by a sequence drawn uniformly from the corresponding UniRef90
cluster (about 65M unique sequences), 15% of the tokens selected for masking, long proteins cropped to random windows
of 1,024 tokens. Its vocabulary holds the amino acids, a few rare or ambiguous letters and special tokens, and no
weight is inherited from a text model. UniProt metadata were used only to filter the data (entries annotated
"artificial sequence" removed); no description, name, GO term, keyword or label entered training. Prot2Text proteins
are Swiss-Prot entries, which UniRef covers, so most test sequences, or a UniRef90 neighbour, were probably among its
training sequences, though never their descriptions.

`platonic/modalities/protein.py` reads it with the stock `transformers` `EsmModel` (no remote code) in fp16: token ids
are read from its one-token-per-residue vocabulary (`<cls>`, the first 1,022 residues, `<eos>`), batches are sorted by
length, and the feature is the masked mean of the last hidden states over the residue positions only (no `<cls>`,
`<eos>` or padding), 1280-d. The same module also provides `facebook/esm2_t36_3B_UR50D`,
`Rostlab/prot_t5_xl_half_uniref50-enc` (ProtT5-XL-U50) and `ElnaggarLab/ankh-large` (Ankh, CC BY-NC-SA 4.0), all
trained on sequences only and selectable with `ANCHOR=<name>`. Models trained with text or text-derived annotations
(ProtST, ProteinCLIP, ProtT3, BioT5, ProtLLM, InstructProtein, Prot2Text, Evolla, ProteinGPT, ProtChatGPT, Pinal,
ProteinDT, OntoProtein, ProteinBERT, ESM3) are excluded.
