"""BRICS fragmentation of a molecule into atom-index groups with vocabulary labels."""

from abc import ABC, abstractmethod
from pathlib import Path

import networkx as nx
import torch
from rdkit import Chem
from rdkit.Chem import BRICS

from .vocab import FragmentVocab

__all__ = [
    "AbstractMolFragment",
    "BricsFragmentation",
    "brics_fragmentation",
    "fragments_atomidx",
]


class AbstractMolFragment(ABC):
    @abstractmethod
    def get_fragments(
        self,
        mol: Chem.Mol,
    ) -> tuple[list[list[int]], torch.Tensor]:
        pass


def fragments_atomidx(mol: Chem.Mol, break_atomidx: list[tuple[int, int]]):
    """Sorted atom indices of each connected piece after removing the given bonds."""
    n_atoms = mol.GetNumAtoms()

    graph = nx.Graph()
    graph.add_nodes_from(range(n_atoms))
    graph.add_edges_from(
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    )
    graph.remove_edges_from(break_atomidx)

    fragments = list(map(sorted, nx.connected_components(graph)))
    return fragments


class BricsFragmentation(AbstractMolFragment):
    """Splits a molecule at its BRICS bonds and labels each piece by its SMILES."""

    def __init__(self, vocab_path: Path) -> None:
        super().__init__()
        self.vocab = FragmentVocab.load(vocab_path)
        self.unknown = self.vocab.unknown

    def get_fragments(
        self,
        mol: Chem.Mol,
    ) -> tuple[list[list[int]], torch.Tensor]:
        frag_idx = brics_fragmentation(mol)
        frag_smis = [Chem.MolFragmentToSmiles(mol, frag) for frag in frag_idx]
        return (
            frag_idx,
            torch.tensor(
                [self.vocab[smi] for smi in frag_smis],
                dtype=torch.long,
            ),
        )


def brics_fragmentation(mol: Chem.Mol) -> list[list[int]]:
    break_atomidx: list[tuple[int, int]] = [
        b for b, *_ in BRICS.FindBRICSBonds(mol)
    ]
    frag_idx = fragments_atomidx(mol, break_atomidx)
    return frag_idx
