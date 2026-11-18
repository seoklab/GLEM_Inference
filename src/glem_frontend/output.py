"""Output types and the conversion from flat network outputs to embedding views."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor

from .batching import MolBatchInfo
from .contract import OUTPUT_NAMES

__all__ = [
    "LigandEmbedding",
    "LigandForwardOutput",
    "as_flat_outputs",
    "pack_flat_outputs",
    "pool_atom_embedding",
    "select_return",
]


def pool_atom_embedding(
    atom_single: Tensor,
    atom_node_mask: Tensor,
    pooling: str = "mean",
) -> Tensor:
    """Aggregate atom embeddings (batch, max_atoms, dim) into (batch, dim).

    atom_node_mask is the boolean valid-atom mask (batch, max_atoms);
    pooling is "mean" or "sum".
    """
    masked = atom_single * atom_node_mask.unsqueeze(-1)
    if pooling == "mean":
        denom = torch.sum(atom_node_mask, dim=1).unsqueeze(-1)
        return torch.sum(masked, dim=1) / denom
    if pooling == "sum":
        return torch.sum(masked, dim=1)
    raise ValueError(
        f"Unknown pooling={pooling!r}. Choose from 'mean', 'sum'."
    )


@dataclass
class LigandEmbedding:
    """Ligand embeddings selected by a return_as mode.

    mol is always set; the other fields are filled depending on the mode.
    coord is set only by GLEM-X hierarchical views.
    """

    mol: Tensor
    atom: Tensor | None = None
    frag: Tensor | None = None
    atom_mask: Tensor | None = None
    frag_mask: Tensor | None = None
    coord: Tensor | None = None


@dataclass
class LigandForwardOutput:
    """The 9 flat network outputs by name, plus the batch information."""

    emb_atom_single: Tensor
    emb_atom_pair: Tensor
    emb_frag_single: Tensor
    emb_frag_pair: Tensor
    emb_rep: Tensor
    atom_n_mask: Tensor
    atom_e_mask: Tensor
    frag_n_mask: Tensor
    frag_e_mask: Tensor
    batch_metadata: MolBatchInfo | None = None


def as_flat_outputs(
    outputs: Mapping[str, Tensor] | Sequence[Tensor],
) -> "OrderedDict[str, Tensor]":
    """Normalise network outputs to an ordered dict keyed by OUTPUT_NAMES.

    Accepts a mapping that holds all 9 names or a sequence of 9 tensors in
    contract order.
    """
    if isinstance(outputs, Mapping):
        missing = [n for n in OUTPUT_NAMES if n not in outputs]
        if missing:
            raise ValueError(f"network outputs lack {missing}")
        return OrderedDict((n, outputs[n]) for n in OUTPUT_NAMES)
    outputs = tuple(outputs)
    if len(outputs) != len(OUTPUT_NAMES):
        raise ValueError(
            f"expected {len(OUTPUT_NAMES)} output tensors, got {len(outputs)}"
        )
    return OrderedDict(zip(OUTPUT_NAMES, outputs))


def pack_flat_outputs(
    outputs: Mapping[str, Tensor] | Sequence[Tensor],
    batch_metadata: MolBatchInfo | None = None,
) -> LigandForwardOutput:
    """Wrap the 9 flat network outputs into a LigandForwardOutput."""
    flat = as_flat_outputs(outputs)
    return LigandForwardOutput(
        emb_atom_single=flat["emb_atom_single"],
        emb_atom_pair=flat["emb_atom_pair"],
        emb_frag_single=flat["emb_frag_single"],
        emb_frag_pair=flat["emb_frag_pair"],
        emb_rep=flat["emb_rep"],
        atom_n_mask=flat["atom_node_mask"],
        atom_e_mask=flat["atom_edge_mask"],
        frag_n_mask=flat["frag_node_mask"],
        frag_e_mask=flat["frag_edge_mask"],
        batch_metadata=batch_metadata,
    )


def select_return(
    output: LigandForwardOutput,
    return_type: str = "mol",
    pooling: str | None = None,
) -> LigandEmbedding | LigandForwardOutput:
    """Select the "mol", "atom", "frag", "hierarchical" or "raw" view.

    pooling=None takes mol from the network's molecule vector; "mean" or
    "sum" pools the atom embeddings instead. "raw" returns output unchanged.
    """
    if return_type == "raw":
        return output

    atom_emb = output.emb_atom_single
    frag_emb = output.emb_frag_single
    atom_mask = output.atom_n_mask
    frag_mask = output.frag_n_mask

    if pooling is None:
        mol_emb = output.emb_rep
    else:
        mol_emb = pool_atom_embedding(atom_emb, atom_mask, pooling)

    if return_type == "mol":
        return LigandEmbedding(mol=mol_emb)
    if return_type == "atom":
        return LigandEmbedding(mol=mol_emb, atom=atom_emb, atom_mask=atom_mask)
    if return_type == "frag":
        return LigandEmbedding(mol=mol_emb, frag=frag_emb, frag_mask=frag_mask)
    if return_type == "hierarchical":
        return LigandEmbedding(
            mol=mol_emb,
            atom=atom_emb,
            frag=frag_emb,
            atom_mask=atom_mask,
            frag_mask=frag_mask,
            coord=None,
        )

    raise ValueError(
        f"Unknown return_type={return_type!r}. Choose from "
        "'mol', 'atom', 'frag', 'hierarchical', 'raw'."
    )
