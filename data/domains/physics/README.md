# Domain `physics`: a window of a physics simulation (The Well) <-> a description of the physical system

An input is a short window (4 consecutive stored snapshots) of one trajectory of a 2D simulation from The Well; its
text names the system, its governing physics and its swept parameters (regime, Rayleigh, Prandtl, Reynolds, Schmidt
numbers, cooling time, ...), written by deterministic templates from the parameters the HDF5 file stores. No
input-text pair is used for training except the few-pair fits (`physics-train`): the text corpus and the input pool
come from disjoint trajectories (halves A and B of The Well's training split), and the val and test pairs (The Well's
valid and test splits) are only for scoring. The domain covers 7 systems of The Well and 10,700 windows (about 126 GB,
in `runs/domains_raw/physics/inputs/`).

## Files (`data/domains/physics/`)

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 21,000 | `text` | descriptions of half-A training trajectories (3,000 per system), text only |
| `images.parquet` | 8,400 | `path` | windows of half-B training trajectories (1,200 per system), no text |
| `val.parquet` | 300 | `path`, `captions` (4 str), `params` (JSON), `id` | windows of The Well's valid split, 42-43 per system |
| `test.parquet` | 2,000 | same | windows of The Well's test split, 285-286 per system |
| `anchor.txt` | | | the anchor model id (one line) |
| `modality.txt` | | | `snapshot of a physics simulation` |
| `scripts/` | | | `build.py` (index, plan, fetch, write, train) |

The `write` step also writes a local `stats.json` (counts, checks and scorer results), which is not tracked.

`params` (val/test) is the JSON of the trajectory's parameters: always `system`, the scored parameters (below), and
extras used by the templates (`F`, `k`, `n_shear`, `n_blobs`, `width`, `toward`, `Re`, `Wi`, `beta`, `gas`).

Related domains: `physics-train` (the 8,400 pool windows with their 4 captions and params, for
`fit:physics-train:<k>`, written by `build.py train`), and, for the VLM baselines only, `physics-img` and
`physics-imglast` (val/test with `path` = a PNG drawn by `scripts/physics_images.py`: `grid` = every channel x the 4
snapshots, `last` = the last snapshot per channel; labels = field names and components only) and their `-train` twins
(the first 3,000 shuffled pairs drawn).

## Inputs

Each `path` is an absolute `.npy` under `runs/domains_raw/physics/inputs/<id[:2]>/<id>.npy`, with an opaque name
(`id` = first 16 hex digits of sha1("url|trajectory|t0|4")), so paths carry no system name.
- Array: float32 `[T=4, H, W, C]`, steps t0..t0+3 of one trajectory (stride 1, The Well's stored time step), the raw
  stored values (no normalisation; Walrus normalises each channel by its RMS over the window). Axes as stored (x, y).
  Channels in The Well's flattened order: scalar fields, then each vector field's (x, y), then each tensor field's (xx,
  xy, yx, yy).
- Sidecar `<id>.json`: `{"fields": [[scalar fields], [vector fields], [tensor fields]], "bcs": [[lo, hi] for x, y]}`,
  boundary codes 0 wall, 1 open, 2 periodic (computed as the_well's `WellDataset._padding_bcs`). The sidecar holds no
  system name, but field names (e.g. `A, B` for Gray-Scott, `buoyancy`) are part of the input and nearly identify the
  system.
- t0 is drawn uniformly (seed 0, without replacement per trajectory) from [ceil(0.1 n_steps), n_steps - 4]: the first
  10% of each trajectory is skipped (initial conditions are shared across parameter values, e.g. Rayleigh-Bénard).

| system (key) | The Well dataset | grid H x W | C | fields | BCs (x; y) | steps | traj. train/valid/test | window MB |
|---|---|---|---|---|---|---|---|---|
| Gray-Scott (`gray_scott`) | gray_scott_reaction_diffusion | 128 x 128 | 2 | A, B | periodic; periodic | 1001 | 960 / 120 / 120 | 0.5 |
| active matter (`active_matter`) | active_matter | 256 x 256 | 11 | concentration, velocity, D, E (tensors) | periodic; periodic | 81 | 175 / 24 / 26 | 11.5 |
| Rayleigh-Bénard (`rayleigh_benard`) | rayleigh_benard | 512 x 128 | 4 | buoyancy, pressure, velocity | periodic; wall | 200 | 1400 / 175 / 175 | 4.2 |
| shear flow (`shear_flow`) | shear_flow **v2.0** | 256 x 512 | 4 | tracer, pressure, velocity | periodic; periodic | 200 | 896 / 112 / 112 | 8.4 |
| turbulent radiative layer (`turbulent_radiative_layer`) | turbulent_radiative_layer_2D | 128 x 384 | 4 | density, pressure, velocity | periodic; open | 101 | 72 / 9 / 9 | 3.1 |
| viscoelastic (`viscoelastic`) | viscoelastic_instability_v2 | 512 x 512 | 8 | pressure, c_zz, velocity, C (tensor) | periodic; wall | 20 or 60 | 210 / 22 / 22 | 33.6 |
| Euler quadrants (`euler`) | euler_multi_quadrants_periodicBC + _openBC | 512 x 512 | 5 | energy, density, pressure, momentum | periodic or open | 101 | 8000 / 1000 / 1000 | 21.0 |

## Text: templates (`platonic.modalities.physics.describe`)

Four templates per system (k = 0..3), filled from the file's attributes and scalars (and, for Gray-Scott pattern
names, viscoelastic states and Euler gases, the file name). Numbers >= 1,000 are written in one of three styles
(`10^8` / `5 × 10^4`, `1e8` / `5e4`, `100,000,000`). Each `text.parquet` row draws a template and a style (seed 0),
so a parameter set has up to 12 strings; each val/test input lists the 4 templates as `captions` (style k mod 3).
Qualitative clauses are derived from the parameters exactly: Prandtl/Schmidt < 1, = 1, > 1 -> "heat (the tracer)
diffuses faster than / at the same rate as / slower than momentum"; t_cool <= 0.1 / <= 0.56 / larger -> fast /
intermediate / slow cooling.

| system | varies across trajectories (scored bins) | templates say (example, k = 0) |
|---|---|---|
| gray_scott | pattern: gliders, bubbles, maze, worms, spirals, spots (6; (F, k) one-to-one) | "A Gray-Scott reaction-diffusion simulation of two chemical species A and B on a periodic square domain, with feed rate F = 0.029 and kill rate k = 0.057, which forms the maze pattern." |
| active_matter | alpha in {-1..-5} (5), zeta in {1, 3, ..., 17} (9) | "Active matter: a continuum kinetic model of rod-like active particles in a Stokes fluid, with active dipole strength α = -3 and alignment strength ζ = 9." |
| rayleigh_benard | Rayleigh in {1e6..1e10} (5), Prandtl in {0.1, 0.2, 0.5, 1, 2, 5, 10} (7) | "Two-dimensional Rayleigh-Bénard convection: a horizontally periodic fluid layer heated from below and cooled from above, at Rayleigh number 10^8 and Prandtl number 0.5." |
| shear_flow | Reynolds in {1e4, 5e4, 1e5, 5e5} (4), Schmidt in {0.1..10} (7); text also n_shear (2 or 4) | "A two-dimensional periodic shear flow of an incompressible fluid carrying a passive tracer, at Reynolds number 5 × 10^4 and Schmidt number 2, started from 4 shear layers." |
| turbulent_radiative_layer | t_cool in {0.03, 0.06, 0.1, 0.18, 0.32, 0.56, 1, 1.78, 3.16} (9) | "A two-dimensional turbulent radiative mixing layer: hot dilute gas moving over cold dense gas, where turbulent mixing creates intermediate-temperature gas that cools radiatively, with cooling time t_cool = 0.32." |
| viscoelastic | state: EIT, CAR, SAR, edge EIT-laminar, edge EIT-SAR (5; Re 1000, Wi 50, β 0.9 fixed); text also the edge trajectory's direction (toward chaos / laminar / SAR, not scored) | "Viscoelastic channel flow of a dilute polymer solution (Re = 1000, Wi = 50, viscosity ratio β = 0.9) in the chaotic arrowhead regime (CAR), a chaotic state with a weak polymer arrowhead structure." |
| euler | gamma (10 values, 1.13-1.76, each a named gas from the file name), boundary periodic / open (2) | "Compressible Euler equations for an inviscid gas: a two-dimensional four-quadrant Riemann problem with adiabatic index γ = 1.4 (dry air at 20 °C) and periodic boundaries." |

Templates k = 1..3 reorder and rephrase (e.g. "Buoyancy-driven thermal convection between two horizontal walls
(Rayleigh-Bénard setup) with Ra = 1e8 and Pr = 0.5; heat diffuses faster than momentum."); all 28 are in
`platonic/modalities/physics.py`. The descriptions come from the dataset cards and the stored parameters; no language
model wrote them.

The text corpus has 21,000 rows and 1,266 distinct strings (Gray-Scott 24, viscoelastic 28, turbulent radiative layer
36, Euler 80, active matter 176, Rayleigh-Bénard 420, shear flow 502). Because the text is a function of the parameters,
15,425 rows equal some test caption: the corpus and the test inputs come from disjoint trajectories but share
parameter sets, as COCO-style captions repeat across images.

## Metric (`platonic.reports.physics_scores`, parser `platonic.modalities.physics`)

The score reported for this domain is the mean of the system accuracy and of the parameter accuracy
(`platonic.reports.physics_scores(rows, split)`, rows = dicts with `path` and `pred`, reference parameters looked up by
window id). It wraps `platonic.modalities.physics.physics_scores`, which takes (predicted text, reference `params`)
pairs, e.g. `physics_scores(zip(predictions, test.params))`, and returns the accuracy of the system (7-way), the
accuracy of each scored parameter of the reference's system (`<system>/<param>`), and their mean `params`. Parsing
(`platonic.modalities.physics.parse`, which works on any free text; lower-cased, with unicode superscripts, minus signs
and thousands separators normalised):
- system: the system whose keyword occurs first in the text (keywords in `SYSTEMS`, e.g. "Gray-Scott",
  "reaction-diffusion", "active matter", "Rayleigh-Bénard", "convection", "shear flow", "radiative", "cooling time",
  "viscoelastic", "polymer", "Euler", "Riemann problem", "quadrant");
- a numeric parameter: the first number written right after its name (with filler words such as "of", "about", "=")
  or after its symbol followed by =, ≈, ~, :, "of" or "is" (`ALIASES`: "Rayleigh number"/Ra, "Prandtl number"/Pr,
  "Reynolds number"/Re, "Schmidt number"/Sc, "cooling time"/t_cool, "dipole strength"/α, "alignment strength"/ζ,
  "adiabatic index"/"ratio of specific heats"/γ); 1e8, 10^8, 10⁸, 5 × 10^4, 50,000 and "100 million" all read. It is
  then binned: bins are the Voronoi cells of the sweep values (log10 scale for Ra, Pr, Re, Sc, t_cool; |alpha|), the
  two end bins reach half a step beyond the extreme values, and a value outside every bin is wrong. Gamma may also
  come from an unambiguous gas name (argon, propane, ethane, carbon dioxide, water vapour) when no number is written;
- Gray-Scott pattern: the first pattern word (glider, bubble, maze/labyrinth, worm, spiral, spot), else the pattern
  whose (F, k) is nearest the numbers read for F and k;
- viscoelastic state: "edge" -> edge state (EIT-laminar if "laminar" occurs, else EIT-SAR if "arrowhead"/SAR occurs);
  else "chaotic arrowhead"/CAR, then "arrowhead"/SAR, then "elasto-inertial turbulence"/EIT (abbreviations in capitals
  only);
- Euler boundary: "periodic" or an open-boundary word (open, outflow, extrapolat-, transmissive, non-reflecting,
  absorbing, zero-gradient), whichever comes first.
Parameters are read whatever system is found; a parameter that is not read counts as wrong. The `write` step checks
that the scorer reads every text row and every test reference back as its own system and parameters.

## Splits

- Trajectory = (file, index) of The Well. val = windows of The Well's `valid` split, test = windows of its `test`
  split; `text` and `images` = halves A and B of its `train` split: in each training file (= one parameter set) the
  trajectories are permuted (numpy `default_rng(0)`) and the first floor(n/2) go to A, the rest to B. So every
  parameter set of the training split is in both halves, and no trajectory is in two of A, B, val, test (A: 4,842
  trajectories with text rows, B 3,071, val 227, test 750).
- Windows are drawn by cycling over the files (parameter sets) of a system and, within a file, over its trajectories,
  so parameter sets are balanced; a trajectory gives several windows only when it must (e.g. the 9 test trajectories
  of the turbulent radiative layer give about 32 overlapping windows each).
- The text rows of A are drawn the same way (no data are read: the text depends on the trajectory's parameters only).
- Content check by the `write` step: one stored frame per used trajectory (step ceil(0.1 n_steps), first scalar field,
  md5) shares no frame across roles. One pair inside half A shares that frame (euler openBC gamma 1.13, trajectories 3
  and 206 of the training file, possibly a duplicated trajectory in The Well); both are text-only.
- The private provenance record `runs/domains_raw/physics/manifest.parquet` (role, system, file, trajectory, t0, params,
  text) must not be given to training code.

## Anchor

`polymathic-ai/walrus`: Walrus (McCabe et al., "Walrus: A Cross-Domain Foundation Model for Continuum Dynamics", arXiv
2511.15684, 2025), HF `polymathic-ai/walrus` at revision `f8fd578e7d8a15d2e510d32d5952b9eddc37548c`, files
`walrus.safetensors` (5.1 GB, 1.3B parameters) and `extended_config.yaml`, MIT licence; both are downloaded from the
Hub on first use.

- **Training, no text.** Autoregressive next-step prediction of physical fields (a per-field normalised L1 loss on
  u(t+1) - u(t)) on 19 simulation datasets (The Well and FlowBench), trained from scratch; no caption, no label, no text
  tower.
- **Code.** The authors' packages walrus (github `PolymathicAI/walrus` @ `73f2cf6`, MIT) and the_well (github
  `PolymathicAI/the_well` @ `aac88c0`, BSD-3), installed with `--no-deps` into the isolated venv `runs/walrus_venv`
  (commands below), whose site-packages `platonic/modalities/physics.py` appends to `sys.path` after the main
  environment's packages; `platonic/domain.py` sends any name of `platonic.modalities.physics.MODELS` (with an optional
  `:<block>` suffix) there.
- **Network and input.** `walrus.models.IsotropicModel` built by hydra from the config's `model` section (40 space-time
  blocks, 1,408-d, adaptive-stride convolutional encoder, 67 field ids), weights loaded strictly. Input: one `.npy`
  window with its sidecar, prepared as the training pipeline does (`InflatedWellDataset` and
  `ChannelsFirstWithTimeFormatter`): 2D data inflated to 3D (a singleton third axis, zero z components of vectors and
  tensors, periodic third axis), field ids from the config's `field_index_map_override`, layout [T, B, C, H, W, 1], and
  per-sample RMS normalisation of each channel over time and space (`SamplewiseRevNormalization`, eps 1e-5). No field
  transform (Walrus applies none to these 7 datasets). Patch jittering stays on, as in Walrus's training and
  inference; the torch and numpy generators are forked and seeded with 0 for each batch, so features do not depend on
  batching beyond TF32 rounding.
- **Readout.** The output of processor block 40 of 40 (`polymathic-ai/walrus:<k>` reads block k, 0-indexed) at the
  last time step of the window (the block is causal in time, so this step has seen the whole window), averaged over its
  spatial tokens: 1,408-d, float32. The forward pass stops after that block (the decoder is not run).
- **Inputs seen in pretraining, never their text.** Walrus was pretrained on the training splits of all 7 datasets
  used here (gray_scott_reaction_diffusion, active_matter, rayleigh_benard, shear_flow v1.0,
  turbulent_radiative_layer_2D, viscoelastic_instability v1, euler_multi_quadrants open and periodic), so the pool
  windows (half B of The Well's training split) are training inputs of the anchor; the val and test windows come from
  The Well's valid and test splits. shear_flow v1.0's validation and test splits copied training trajectories; this
  domain uses v2.0, whose valid and test initial conditions are disjoint from train, but Walrus's v1.0 training set
  may contain trajectories equal to v2.0 test ones (not checked).

## Sources, licences, access

- The Well (Ohana et al., "The Well: a large-scale collection of diverse physics simulations for machine learning",
  NeurIPS 2024 D&B), data CC-BY-4.0 (dataset cards), code BSD-3. Files are read from the Flatiron server listed in
  the_well's registry
  (`https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/<dataset>/data/<split>/<file>.hdf5`;
  `the_well/utils/registry.yaml` of the_well @ `aac88c0`, copied to `runs/domains_raw/physics/registry.yaml`), the
  same files as `hf://datasets/polymathic-ai/<dataset>` except shear_flow (v2.0 on Flatiron; the Hugging Face copy is
  v1.0, whose val/test splits copied about 80% of the training trajectories). The HDF5 files are uncompressed and
  contiguous, so `build.py` reads each window with HTTP byte ranges (fsspec + h5py); no file is downloaded whole.
- Whole-dataset sizes (not downloaded): Gray-Scott 153.8 GB, active matter 51.3 GB, Rayleigh-Bénard 342 GB, shear flow
  437.5 GB, turbulent radiative layer 6.9 GB, viscoelastic 66 GB, Euler 5.17 TB.
- Read for this domain: about 132 GB over HTTP (126 GB of windows, 6 GB of fingerprint frames and the HDF5 metadata),
  plus the Walrus checkpoint (5.1 GB). On disk: 118 GiB of windows, `trajectories.parquet` (index of all 14,639
  trajectories), `manifest.parquet` and `hashes.parquet` under `runs/domains_raw/physics/`.

## Exact commands

Run from the repository root; each `sbatch` step starts after the previous one has finished.

```bash
python -m venv --system-site-packages runs/walrus_venv && runs/walrus_venv/bin/pip install --no-deps \
  'walrus @ git+https://github.com/PolymathicAI/walrus.git@73f2cf6b4c5871c8f5434802725b55666c66b5ab' \
  'the_well @ git+https://github.com/PolymathicAI/the_well.git@aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44'
R=runs/domains_raw/physics; S=data/domains/physics/scripts/build.py; mkdir -p $R
cp $(runs/walrus_venv/bin/python -c "import os, the_well; print(os.path.dirname(the_well.__file__))")/utils/registry.yaml $R/registry.yaml
sbatch $SLURM_CPU --cpus-per-task=16 --mem=32G --time=2:00:00 --wrap "python -I $S index 16"
sbatch $SLURM_CPU --cpus-per-task=4 --mem=16G --time=1:00:00 --wrap "python -I $S plan"
sbatch $SLURM_CPU --cpus-per-task=32 --mem=64G --time=12:00:00 --wrap "python -I $S fetch 24"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=2:00:00 --wrap "python -I $S write"
sbatch $SLURM_CPU --cpus-per-task=4 --mem=16G --time=1:00:00 --wrap "python -I $S train"
sbatch $SLURM_CPU --cpus-per-task=32 --mem=64G --time=2:00:00 --wrap "python -m scripts.physics_images 3000 grid && python -m scripts.physics_images 3000 last"
```

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test) is produced by `sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue
scripts/slurm/domain_levels.sh physics physics jepa-physics`; [docs/REPRODUCE.md](../../../docs/REPRODUCE.md) gives
the steps before it.

## Caveats

- Field names in the sidecars nearly name the system; the VLM images show them as labels.
- The test set is balanced over systems (285-286 windows each), not over parameter values; a few systems have few
  test trajectories (turbulent radiative layer 9, viscoelastic 22, active matter 26), so their windows overlap in time.
- Walrus saw the pool windows' trajectories in pretraining (The Well's training split), never the val/test ones (except
  possibly for shear_flow, see Anchor), and never any text.
