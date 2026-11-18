# GLEM inference

Molecular embeddings from two trained models:

- **GLEM-L** embeds a small molecule on its own.
- **GLEM-X** embeds a ligand together with its surroundings (protein residues
  and other ligands within 7 Å) in an mmCIF structure.

Both return a 512-value vector per molecule, and per-atom and per-fragment
vectors on request. Runs on CPU or CUDA. Requires Python 3.10.

## Install

The model files are stored with Git LFS, so install
[git-lfs](https://git-lfs.com) first.

```sh
git lfs install
git clone https://github.com/seoklab/GLEM_Inference.git
cd GLEM_Inference
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only PyTorch
python -m pip install .
```

- If the model files were not downloaded (loading fails), run `git lfs pull`.
- The install needs about 1 GB of temporary space; if `/tmp` is small, run
  `export TMPDIR=<directory with space>` first.
- A long warning ending in `check.warn(importable)` during install is harmless.
  The `build/` folder it leaves can be deleted.

## GLEM-L

```sh
glem-embed --smiles CCO c1ccccc1 --output ligands.npy
glem-embed --sdf molecules.sdf --output molecules.npy
```

```python
from glem_l import load_embedder

embedder = load_embedder(device="cpu")      # or "cuda"
out = embedder.embed_smiles(["CCO", "c1ccccc1"])
out.mol                                     # (2, 512) tensor
```

`embed_sdf(paths)` and `embed_mols(rdkit_mols)` work the same way.
`return_as="atom"`, `"frag"` or `"hierarchical"` also returns per-atom and
per-fragment vectors with masks.

## GLEM-X

```sh
# target ligand inside the structure, chosen by its mmCIF chain id (label_asym_id)
glem-embed --model glem-x --cif examples/7qgw.cif.gz --chain K --output target.npy
# structure without the ligand, plus the ligand as SDF in the same coordinates
glem-embed --model glem-x --cif protein.cif --target-sdf ligand.sdf --output target2.npy
# ligands without a structure
glem-embed --model glem-x --smiles CCO c1ccccc1 --output ligands_x.npy
```

```python
from glem_x import load_glemx

glemx = load_glemx(device="cpu")            # or "cuda"
emb = glemx.embed_cif("examples/7qgw.cif.gz", target_chain_id="K")
emb.mol                                     # (1, 512) tensor
emb = glemx.embed_structure("protein.cif", "ligand.sdf")
emb = glemx.embed_smiles(["CCO", "c1ccccc1"])
```

`--cutoff` (default 7.0 Å) and `--max-context` (default 48 molecules) set how
much surrounding structure is used.

## Inputs

| Input | GLEM-L | GLEM-X |
|---|---|---|
| SMILES | yes | yes |
| SDF / MOL / MOL2 file (optionally `.gz`) | yes | yes |
| RDKit `Mol` (heavy atoms only, stereochemistry assigned) | yes | yes |
| mmCIF file (`.cif` or `.cif.gz`) | no | yes |
| PDB file | no | no (convert to mmCIF first) |

## Notes

- The first mmCIF input loads a chemical component dictionary: about 35 s and
  8 GB of memory, once per `load_glemx`.
- A large cofactor near the target can make one GLEM-X call take a few minutes
  on CPU.
- Results can differ slightly between CPU types, thread counts and GPUs.
- `examples/` has two short scripts that run both models.
- Third-party notices are in `NOTICE`.
