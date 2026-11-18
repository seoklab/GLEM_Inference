"""Atom featurizers for the 2-D and the 3-D graph."""

import math
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Atom
from torch.nn import functional as F

from ..vocab import AtomVocab
from .base import AbstractAtomFeaturizer, AtomFeatures, initialize_feature

__all__ = ["Atom3DFeaturizer", "BaselineAtomFeaturizer"]


def get_chirality(atom: Chem.Atom) -> int:
    if atom.HasProp("_CIPCode"):
        chirality = atom.GetProp("_CIPCode")
        if chirality == "R":
            return 1
        elif chirality == "S":
            return 2
        else:  # None
            return 0
    return 0


def get_partial_charge(atom: Atom) -> float:
    """Returns the Gasteiger partial charge if available, otherwise 0"""
    if atom.HasProp("_GasteigerCharge"):
        charge = atom.GetDoubleProp("_GasteigerCharge")
        if math.isnan(charge) or math.isinf(charge):
            return 0.0
        else:
            return charge
    return 0.0


class BaselineAtomFeaturizer(AbstractAtomFeaturizer):
    """One-hot element, hydrogen count, chirality and valence; positions are zero."""

    def __init__(self, vocab_path: Path):
        self.vocab = AtomVocab.load(vocab_path)

    def features(self, mol: Chem.Mol) -> AtomFeatures:
        try:
            Chem.AssignCIPLabels(mol)
        except RuntimeError:
            pass
        atoms: list[Chem.Atom] = mol.GetAtoms()

        labels = torch.tensor(
            [self.vocab[atom.GetAtomicNum()] for atom in atoms],
            dtype=torch.long,
        )

        scalar = initialize_feature(len(atoms), self.num_features())
        scalar[:, : len(self.vocab)] = F.one_hot(labels, len(self.vocab)).to(
            scalar
        )
        for i, atom in enumerate(atoms):
            self._single_atom_scalar(atom, scalar[i])

        return AtomFeatures(scalar, initialize_feature(len(atoms), 3))

    def _single_atom_scalar(
        self,
        atom: Chem.Atom,
        output: torch.Tensor,
    ):
        valence = min(atom.GetTotalValence(), 7)
        output[len(self.vocab) + atom.GetTotalNumHs()] = 1
        output[len(self.vocab) + 6 + get_chirality(atom)] = 1
        output[len(self.vocab) + 9 + valence] = 1

    def num_features(self):
        return len(self.vocab) + 17


class Atom3DFeaturizer(AbstractAtomFeaturizer):
    """Like the 2-D featurizer plus the Gasteiger charge; positions come from the conformer."""

    def __init__(self, vocab_path: Path):
        self.vocab = AtomVocab.load(vocab_path)

    def features(self, mol: Chem.Mol) -> AtomFeatures:
        # The molecule must be sanitized before this call.
        AllChem.ComputeGasteigerCharges(mol)
        try:
            Chem.AssignCIPLabels(mol)
        except RuntimeError:
            pass
        atoms: list[Chem.Atom] = mol.GetAtoms()

        labels = torch.tensor(
            [self.vocab[atom.GetAtomicNum()] for atom in atoms],
            dtype=torch.long,
        )

        scalar = initialize_feature(len(atoms), self.num_features())
        scalar[:, : len(self.vocab)] = F.one_hot(labels, len(self.vocab)).to(
            scalar
        )
        for i, atom in enumerate(atoms):
            self._single_atom_scalar(atom, scalar[i])

        return AtomFeatures(
            scalar,
            torch.tensor(
                mol.GetConformer().GetPositions(),
                dtype=torch.float32,
            ),
        )

    def _single_atom_scalar(
        self,
        atom: Chem.Atom,
        output: torch.Tensor,
    ) -> None:
        valence = min(atom.GetTotalValence(), 8)
        num_h = min(atom.GetTotalNumHs(), 4)

        output[len(self.vocab) + num_h] = 1
        output[len(self.vocab) + 5 + get_chirality(atom)] = 1
        output[len(self.vocab) + 8 + valence] = 1
        output[len(self.vocab) + 17] = get_partial_charge(atom)

    def num_features(self):
        return len(self.vocab) + 18
