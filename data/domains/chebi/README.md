# Domain `chebi`: molecule (SMILES) <-> natural-language description (ChEBI-20)

No molecule-text pair is used for training: the text corpus and the molecule pool come from disjoint halves of the
ChEBI-20 training molecules, and the validation and test pairs are only used for choosing and scoring. Raw data live in
`runs/domains_raw/chebi/molt5/` (`RAW` below).

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 13,183 | `text`, `cid` | descriptions of train half A (13,203), minus the 20 equal to a test description; used as text only |
| `images.parquet` | 13,204 | `path`, `cid` | molecules of train half B: `path` = RDKit canonical isomeric SMILES (no description attached) |
| `test.parquet` | 3,300 | `path`, `captions`, `cid`, `smiles_orig` | the whole ChEBI-20 test split; `captions` = [its one description] |
| `val.parquet` | 300 | same as test | 300 pairs of the ChEBI-20 validation split (numpy `default_rng(0)`) |
| `modality.txt` | | | `molecule` (the word that fills the generic view prompts) |
| `scripts/build.py` | | | builds this folder from `RAW` |

The build also writes `stats.json` with its counts and overlap checks. Molecules are SMILES strings in the `path`
column, so `platonic/domain.py` needs no other input type: its `_embed` sends anchors named in
`platonic.modalities.molecule.MODELS` to `platonic/modalities/molecule.py`.

## Splits and leakage

ChEBI-20's own train, validation and test splits (26,407 / 3,301 / 3,300 molecules, 80/10/10, disjoint PubChem CIDs)
are kept. The training molecules are sorted by CID and permuted with `numpy.random.default_rng(0)`: the first half (A)
gives descriptions and the second half (B) gives SMILES. No CID is shared by two of A, B, val and test; the 20 train-A
descriptions identical to a test description (templated texts of related compounds) are removed, and no pool molecule
equals a test or validation molecule (canonical SMILES). Not removed: 729 (A) and 760 (B) training molecules share an
InChIKey skeleton (first block) with a test molecule, i.e. they are stereoisomers or enantiomers of test molecules,
which ChEBI-20 keeps in all splits; their descriptions differ (e.g. "It is an enantiomer of ..."). The release writes
some bond-direction backslashes doubled (4,965 SMILES); RDKit reads them as the same molecule, and `path` holds the
canonical form while `smiles_orig` keeps the original string.

Text: ChEBI annotations collected from PubChem (Edwards et al., Text2Mol, EMNLP 2021) with more than 20 words, the
compound name replaced by "The molecule is" (MolT5). The descriptions average 43.4 words and are templated (class and
substituents, then "It has a role as ...", "It is a conjugate acid/base of ...", "It derives from ..."). Many
statements (roles, sources) cannot be derived from the structure alone.

## Source and licence

ChEBI-20 as released by MolT5 (Edwards et al., EMNLP 2022), github.com/blender-nlp/MolT5 `ChEBI-20_data/`
(repository licence BSD-3-Clause; the text2mol repository that first released ChEBI-20 states no licence). The
descriptions are ChEBI annotations, and ChEBI content is CC BY 4.0 (EMBL-EBI). The descriptions are not redistributed
with this repository. Files (12.7 MB, TSV with CID, SMILES and description):
`train.txt` sha256 f8ad6001a1302fa5e1c7f3dbbe62d6c57deef475d51f417178382f7cda655a32,
`validation.txt` f410b58e6825986577d01b4f0c14b59ed61c1343a15118ba584de4bbcea1508c,
`test.txt` 91776254b54ef13ad701ede0ecdbd7bcd30c19a66e52aa34a6dac8d0e7306d72.

## Download and build

From the repository root (CPU, a few seconds; needs RDKit):

```bash
RAW=$PWD/runs/domains_raw/chebi/molt5; mkdir -p $RAW
for f in train validation test; do curl -sL -o $RAW/$f.txt https://raw.githubusercontent.com/blender-nlp/MolT5/main/ChEBI-20_data/$f.txt; done
python -I data/domains/chebi/scripts/build.py $RAW data/domains/chebi
```

## Metric

The domain enters the paper through the Platonic View Search table. Its score is the search's reward: the R@1 over
the distinct texts through one rotation fitted on half of the validation pairs and scored on the other half, averaged
over five random halvings, with mutual 10-NN breaking ties (`python -m platonic.domain reward chebi ...`);
`python -m platonic.domain align` reports mutual 10-NN, R@1 and R@5 on the test pairs.

## Anchor

`seyonec/PubChem10M_SMILES_BPE_450k`: ChemBERTa (Chithrananda, Grand, Ramsundar 2020, arXiv 2010.09885), Hugging Face
revision c18fccd09b3326bf2d4633412c256d7db872156d. The repository has no model card (its name encodes the data, the
representation, the tokenizer and the number of steps) and states no licence (DeepChem project, research use).

It never saw text. It is a RoBERTa trained from scratch by masked-token prediction (15% of tokens) on 10M canonical
SMILES from PubChem for 3 epochs, with a byte-pair vocabulary of 52K pieces trained on SMILES and 6 layers of 12 heads.
Its vocabulary and depth match no English RoBERTa checkpoint, so no weight was inherited from a text model, and no
description, name, label or property entered training. It was chosen a priori because it is pretrained on PubChem,
the distribution ChEBI-20 is drawn from. As a consequence, some ChEBI-20 molecules may be among its pretraining SMILES,
though never their descriptions.

`platonic/modalities/molecule.py` reads it with the stock `transformers` `RobertaModel` (no remote code): the RDKit
canonical SMILES in, the masked mean of the last hidden states out (768-d). The same module also provides
`DeepChem/ChemBERTa-100M-MLM`, `entropy/roberta_zinc_480m` (SMILES masked language models) and `ecfp4` (a folded Morgan
count fingerprint, training-free), selectable with `ANCHOR=<name>`. Molecule models trained with text (MoleculeSTM,
MolT5, Text2Mol, MoMu, MolCA, BioT5, MolXPT, KV-PLM, CLAMP and every CLIP-like molecule-text model) are excluded.
