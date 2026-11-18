"""Embed a ligand with its protein context, and two ligands without context, using GLEM-X on CPU."""

from pathlib import Path

from glem_x import load_glemx

structure = Path(__file__).resolve().parent.parent / "tests" / "data" / "glemx" / "7qgw_unres_K.cif.gz"
glemx = load_glemx()
target = glemx.embed_cif(structure, target_chain_id="K", return_as="atom")
print(target.mol.shape, int(target.atom_mask.sum()))
print(glemx.embed_smiles(["CCO", "c1ccccc1"]).mol.shape)
