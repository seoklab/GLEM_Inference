"""GLEM-L front end.

Turns SMILES strings, structure files and RDKit Mol objects into the flat
input tensors of the GLEM-L network, and the network's flat output tensors
into molecule, atom and fragment embeddings. Contains no network code: the
network is passed in as a callable (36 tensors in, 9 tensors out).

    import glem_frontend as gf
    emb = gf.embed_smiles(["CCO", "c1ccccc1"], network, return_as="atom")
    emb.mol, emb.atom, emb.atom_mask
"""

from .batching import MolBatchInfo, build_flat_inputs
from .contract import (
    INPUT_NAMES,
    INPUT_SPEC,
    OUTPUT_NAMES,
    OUTPUT_SPEC,
    bind_dims,
    to_device,
)
from .output import (
    LigandEmbedding,
    LigandForwardOutput,
    as_flat_outputs,
    pack_flat_outputs,
    pool_atom_embedding,
    select_return,
)
from .pipeline import (
    GlemFrontend,
    check_outputs,
    default_frontend,
    embed_mols,
    embed_sdf,
    embed_smiles,
    merge_outputs,
    network_device,
    run_network,
)
from .preparation import (
    InputPreparator,
    PreparedBatch,
    PreparedMolecule,
    build_graph_converters,
    default_vocab_paths,
    read_mol_file,
)
from .rdkit_utils import generate_conformer_seeded

__version__ = "0.2.0"

__all__ = [
    "INPUT_NAMES",
    "INPUT_SPEC",
    "OUTPUT_NAMES",
    "OUTPUT_SPEC",
    "GlemFrontend",
    "InputPreparator",
    "LigandEmbedding",
    "LigandForwardOutput",
    "MolBatchInfo",
    "PreparedBatch",
    "PreparedMolecule",
    "as_flat_outputs",
    "bind_dims",
    "build_flat_inputs",
    "build_graph_converters",
    "check_outputs",
    "default_frontend",
    "default_vocab_paths",
    "embed_mols",
    "embed_sdf",
    "embed_smiles",
    "generate_conformer_seeded",
    "merge_outputs",
    "network_device",
    "pack_flat_outputs",
    "pool_atom_embedding",
    "read_mol_file",
    "run_network",
    "select_return",
    "to_device",
]
