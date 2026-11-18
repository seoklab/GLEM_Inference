# GLEM inference: GLEM-L and GLEM-X

One Python distribution, `glem-inference` 0.2.0, that runs two trained
molecular embedding models on CPU or CUDA. Each model ships as frozen TorchScript
network files with their weights embedded, plus readable Python for input
preparation and output handling. No checkpoint, configuration file or model
download is needed. Python 3.10 is required.

- **GLEM-L** (package `glem_l`) embeds one small molecule on its own. It reads
  the molecule as a graph of atoms, BRICS fragments (chemically sensible pieces
  cut at breakable bonds) and one molecule node, in 2-D and in 3-D, and returns
  a 512-value vector per molecule, per atom and per fragment.
- **GLEM-X** (package `glem_x`) embeds a *target* ligand together with its
  *context*: the protein residues and other ligands within 7 Å of it in an
  mmCIF structure. It runs GLEM-L on every molecule of this complex, links them
  into one graph, and refines the target's vectors with a context network (the
  "head"). A ligand given as SMILES, SDF or an RDKit molecule is embedded as a
  complex without context. GLEM-X needs the optional `glemx` dependencies.

Both models use the same GLEM-L network file. GLEM-L carries its epoch-999
pretraining weights. GLEM-X adds only the head file, from its epoch-137
checkpoint, whose GLEM-L part is bit-for-bit the same epoch-999 weights.
GLEM-L's network file was traced from code whose network math is the math those
weights were trained with (commit 99b34b88 of GalaxyMol, the training-code
repository, which is not distributed). **Version 0.1.0 combined
the same GLEM-L weights with later attention code they were not trained with,
so 0.1.0 GLEM-L outputs differ from 0.2.0 and should not be reused.** Fragment
features use aromatic (non-Kekule) fragment SMILES, as in training.
`src/glem_l/artifacts/manifest.json` and `src/glem_x/artifacts/manifest.json`
record weight and code provenance and file hashes.

## Install

The two network files are stored with Git LFS (Large File Storage), so install
[git-lfs](https://git-lfs.com) before cloning:

```sh
git lfs install
git clone https://github.com/seoklab/GLEM_Inference.git
cd GLEM_Inference
```

A clone made without Git LFS holds small text pointers instead of the network
files, and loading fails; run `git lfs pull` inside the clone to fetch them.

In an activated Python 3.10 environment, upgrade pip first, then optionally
install the CPU-only PyTorch wheel to avoid CUDA runtime dependencies:

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .            # GLEM-L dependencies only
python -m pip install ".[glemx]"   # GLEM-L and GLEM-X dependencies
```

Older pip releases (such as 23.0) can fail on the PyTorch index with `No
matching distribution found for flit_core`. The `glemx` extra adds gmol-base
0.1.0b5 (mmCIF reading), nurikit 0.1.0b3, scipy, pandas, pydantic and gemmi at
pinned versions. Both commands install all three packages (`glem_l`, `glem_x`,
`glem_frontend`) with every network file; without the extra, GLEM-X raises an
`ImportError` that names the extra, and the GLEM-X tests are skipped.

The wheel holds every network file: about 890 MB (970 MB unpacked), so
building it used about 1 GB of temporary space. If `/tmp` is small, set
`export TMPDIR=<directory with space>` first. The build also leaves a `build/`
folder (about 1 GB, another copy of the network files) and
`src/glem_inference.egg-info` in the checkout; both can be deleted after
installing. A long setuptools warning ending in `check.warn(importable)` is
printed during the build; it is expected and harmless. For CUDA, install a
compatible PyTorch 2.8.0 build instead (2.8.0+cu129 was tested).
Installation can need network access for dependencies; inference never
downloads anything.

## Inputs

| input | GLEM-L | GLEM-X |
|---|---|---|
| SMILES | yes | yes, without context |
| SDF / MOL / MOL2 file (optionally `.gz`), every record | yes | yes, without context |
| RDKit `Mol` (heavy atoms, stereo assigned) | yes | yes, without context |
| mmCIF file with the target ligand inside (`.cif`, optionally `.gz`) | no | yes |
| mmCIF file without the target, plus the target as SDF or `Mol` in the same frame | no | yes |
| PDB file | no | no: convert it to mmCIF first |

SMILES get a seeded conformer (seed 42 by default; RDKit ETKDGv3 then MMFF94s).
`embed_mols` requires sanitized heavy-atom molecules with stereochemistry
already assigned; explicit hydrogens are rejected, and a molecule without a
conformer gets a seeded one. Unreadable records of structure files are skipped
with a warning, so output rows can be fewer than records.

## GLEM-L

```sh
glem-embed --smiles CCO c1ccccc1 --output smiles_embeddings.npy
python -m glem_l --sdf molecules.sdf --output sdf_embeddings.npy --batch-size 8
```

```python
from glem_l import load_embedder

embedder = load_embedder(device="cpu")
result = embedder.embed_smiles(["CCO", "c1ccccc1"], molecules_per_call=8)
print(result.mol.shape)  # (2, 512)
```

The Python API also provides `embed_sdf(paths)` and `embed_mols(mols)`.
`return_as="mol"`, `"atom"`, `"frag"` or `"hierarchical"` returns a typed
`LigandEmbedding` with `.mol` and the selected `.atom`, `.frag` and mask tensors.
`return_as="raw"` returns `LigandForwardOutput`, including pair tensors and batch
metadata. `pooling=None` uses the model's molecule vector; `"mean"` or `"sum"`
pools atom embeddings instead.

## GLEM-X

```sh
# target ligand inside the file, chosen by its mmCIF label_asym_id
glem-embed --model glem-x --cif 7qgw.cif --chain K --output target.npy
# structure without the ligand, plus the ligand in the same coordinate frame
glem-embed --model glem-x --cif protein.cif --target-sdf ligand.sdf --output target_from_sdf.npy
# ligands without context
glem-embed --model glem-x --smiles CCO c1ccccc1 --output ligands.npy
```

`--cutoff` (default 7.0 Å) and `--max-context` (default 48) set the context
selection; `--comp-id` only adds the CCD id to error messages. `--batch-size`
counts complexes per network call.

```python
from glem_x import load_glemx

glemx = load_glemx(device="cpu")
emb = glemx.embed_cif("7qgw.cif", target_chain_id="K", return_as="hierarchical")
emb.mol, emb.atom, emb.atom_mask, emb.frag, emb.frag_mask, emb.coord

emb = glemx.embed_structure("protein.cif", "ligand.sdf")    # target from an SDF (first record) or Mol
emb = glemx.embed_smiles(["CCO", "c1ccccc1"])               # also embed_sdf, embed_mols

batch = [glemx.prepare_cif("a.cif", "K"), glemx.prepare_structure("b.cif", "ligand.sdf")]
emb = glemx.embed_complexes(batch, return_as="atom")       # several complexes in one call
```

What GLEM-X does with a structure, in order:

1. Reads the first assembly of the mmCIF file with gmol-base and the bundled
   wwPDB Chemical Component Dictionary (CCD). The CCD is loaded on the first
   mmCIF call, once per `load_glemx` object: about 35 s and 8 GB of resident
   memory (measured 33.6 s and 8.1 GB on AMD EPYC 7532). The networks
   themselves take about 1 GB.
2. Picks the target ligand. `embed_cif` takes the first ligand whose
   `label_asym_id` equals the chain id (or `<id>_<n>`); ligands without
   coordinates and water are not context. `embed_structure` first removes
   chains with too few resolved residues, water, unknown chains, clashing
   chains, atoms missing from the CCD and leaving atoms, then adds the target.
3. Keeps residues and ligands with any atom within the cutoff of a target atom,
   at most `max_context` of them, closest first (residues before ligands at
   equal distance). Partly resolved ligands are not context. Peptide bonds
   between consecutive kept residues (at most 2.2 Å), the inter-molecular
   bonds gmol-base reads from the file's `struct_conn` records (covalent and
   metal-coordination links; some glycan links are not read), and one link
   from each context molecule's closest atom to the target join the molecules.
4. Places unresolved atoms at the centre of their molecule's resolved atoms and
   hides them, and the fragments containing them, from the networks. Molecular
   descriptors are withheld for the target and for partly resolved context
   molecules.
5. Runs GLEM-L once for all context molecules and once for all targets of the
   batch, then the head once. The context call pads every molecule to the
   largest one, so a large cofactor in the context can make one call take
   about 2 minutes on CPU (114 s for a context holding a 91-atom cobalamin,
   on 8 AMD EPYC 7532 cores).

`return_as` gives the target's vectors: `"mol"` (batch, 512); `"atom"` and
`"frag"` (batch, n, 512) with masks; `"hierarchical"` adds `coord`, the input
atom coordinates (unresolved atoms at the centre of their molecule's resolved
atoms; the head does not move atoms at inference); `"raw"` returns every node
and edge output with the head input graph and both GLEM-L calls.
**Atom and fragment axes are padded to the largest molecule in the batch,
context included**; use `atom_mask` and `frag_mask`. Vectors also depend
slightly on which complexes share a batch: the RN2 ligand of 7QGW moved by
2.4e-6 (AMD EPYC 7532) and 7.9e-4 (Intel Xeon Gold 6338) in the molecule
vector when batched with another complex.

Differences from the original pipeline: SMILES conformers are seeded (the
original's seed had no effect), `embed_sdf` embeds every record of a file
(the original took the first), and Mol inputs are checked for explicit
hydrogens.

## Verify

After installation, from this directory:

```sh
python -m unittest discover -s tests -v
python examples/embed.py
python examples/embed_glemx.py   # needs the glemx extra
```

The golden outputs in `tests/data` were produced without this package, by the
original training-code pipelines with the same weights; each molecule or
structure is stored with its input so the test feeds exactly the same input.

- GLEM-L: methane (one atom), ethanol (one fragment), 1-benzylimidazole (a
  fragment cut at an aromatic nitrogen), aspirin and a batch of three, made on
  AMD EPYC 7532 with 2 threads and torch 2.8.0+cu129. On that CPU with 2
  threads and torch 2.8.0+cu129 or 2.8.0+cpu the test requires bitwise-identical
  outputs. Otherwise it allows an absolute difference of 1e-3 in the atom
  vectors and 5e-5 in the other outputs, about ten times the largest difference
  measured on Intel Xeon Gold 6338 and 6252N CPUs at 1, 2 and 8 threads (1.0e-4
  and at most 4.7e-6).
- GLEM-X (`tests/data/glemx`, needs the extra): methane, a batch of three
  SMILES ligands, the RN2 ligand of PDB 7QGW with a partly unresolved aspartate
  in its context, the MPD ligand of 7QGW placed into the structure without it,
  and a batch of those two complexes. Made on AMD EPYC 7532 with 8 threads and
  torch 2.8.0+cu129. On that CPU with 8 threads and torch 2.8.0+cu129 or
  2.8.0+cpu the test requires bitwise-identical views. Otherwise
  it allows absolute differences of 1.5e-2 (molecule and fragment vectors),
  3e-2 (atom vectors) and 1e-5 (coordinates), about ten times the largest
  difference measured on Intel Xeon Gold 6338 at 8 threads (1.4e-3, 2.8e-3,
  1.1e-3 and 0).

Masks must always match exactly. The tests also check chunked batches, input
preconditions, the missing-extra message and CLI argument handling. With the
extra installed, the GLEM-X tests load the CCD and need about 12 GB of memory.
Tests also run under pytest if it is available.

## Limits and distribution

- Inference is float32; the loaders disable autocast and reject non-float32
  floating-point inputs. No training or fine-tuning interface is provided.
- **Outputs are bitwise reproducible only on the same CPU type with the same
  thread count and a torch build that computes identically.** The trained
  attention is sharp, so rounding differences between CPUs or thread counts can
  be strongly amplified. Measured between AMD EPYC 7532 and Intel Xeon Gold
  6338:
  - GLEM-L: up to 1.0e-4 for the test molecules. Other inputs can differ more
    than the test tolerance: aspirin read from an SDF conformer by 5.3e-3 in
    atom vectors, rapamycin by 0.059 in fragment vectors and 0.040 in atom
    vectors. Molecules with symmetry-equivalent atoms differ much more: atom
    vectors moved by up to 0.93 (benzonitrile), 0.67 (betaine) and 1.34 in a
    batch, molecule vectors by up to 0.072. For benzene, atom vectors differed by up to 7.2 and the
    molecule vector by 0.24; on the AMD CPU alone, 1 versus 2 threads changed
    them by 1.08 and 0.057, in the training code exactly as in this package.
  - GLEM-X, on 12 reference inputs and 3 two-complex batches at 8 threads:
    ligands without context differ by at most 1.1e-5, except a 37-atom ligand
    (imatinib) whose atom vectors differ by 4.0e-4; structures by up to 5.1e-3
    (atom vectors), 1.7e-3 (molecule vectors) and 1.1e-3 (fragment vectors).
    Coordinates were identical.
- CUDA was tested once, on an NVIDIA RTX A5000 (compute capability 8.6,
  driver 590.48.01) with torch 2.8.0+cu129. Both network files run on CUDA,
  outputs are finite and masks equal the CPU masks; the bundled goldens pass
  the test tolerances there (the tests themselves run on CPU only). GPU
  outputs were not bitwise equal to CPU outputs, and by default not even
  between two GPU runs, because the networks use scatter and index-add
  operations; `torch.use_deterministic_algorithms(True)` with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` makes runs repeat bitwise. Large molecules
  move most: for rapamycin and bradykinin, GLEM-L atom and fragment vectors
  moved by up to about 4e-2 between GPU runs and up to 5.6e-2 against CPU,
  beyond the CPU test tolerance. GLEM-X views stayed within the test
  tolerances, at most 1.5e-3 (molecule) and 2.7e-3 (atom) against the CPU of
  the same host. TF32 matrix products stay off by default
  (`torch.backends.cuda.matmul.allow_tf32` is False); turning them on was not
  tested.
- The 0.2.0 wheel was built with pip and installed into new Python 3.10.20
  virtual environments with torch 2.8.0+cpu and every other dependency from
  PyPI, with and without the `glemx` extra; `pip check` was clean and the full
  test suite passed on AMD EPYC 7532 and on Intel Xeon Gold 6338 and 6252N.
  Other Python versions were not tested.
- The repository contains readable preprocessing, postprocessing and loader
  code, not the original network implementations or training scripts. The
  frozen operation graphs and weights remain inspectable: packaging is basic
  source withholding, not encryption or a secrecy boundary.
- Sizes: GLEM-L network file about 610 MB, GLEM-X head file about 332 MB, CCD
  23 MB, test data 2 MB. The two network files are stored with Git LFS, and a
  clone downloads about 940 MB of them. The wheel includes the same files,
  vocabularies and third-party notices, so it can be distributed
  independently of the checkout.
- `NOTICE` and `LICENSE-APACHE-2.0.txt` preserve third-party attribution
  (gmol-base, DiffSBDD, wwPDB CCD, and gt-pyg, pytorch_scatter, OpenFold and
  PyTorch Geometric code traced into the GLEM-L network file); they do not
  declare a license for the rest of GLEM-L or GLEM-X.
