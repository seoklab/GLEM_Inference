"""Embed two molecules on CPU using the installed package."""

from glem_l import load_embedder

embedder = load_embedder()
result = embedder.embed_smiles(["CCO", "c1ccccc1"], molecules_per_call=2)
print(result.mol.shape)
