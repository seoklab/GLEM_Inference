"""Bond featurizers for the 2-D and the 3-D graph."""

from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from torch.nn import functional as F

from ..vocab import BondVocab
from .base import AbstractBondFeaturizer, BondFeatures, initialize_feature

__all__ = ["Bond2DFeaturizer", "Bond3DFeaturizer"]


def stereo_to_num(stereo: Chem.BondStereo | None) -> int:
    if stereo in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return 1
    elif stereo in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return 2
    else:
        return 0


class Bond2DFeaturizer(AbstractBondFeaturizer):
    """One-hot bond type, aromatic flag and one-hot double-bond stereo."""

    def __init__(self, vocab_path: Path):
        self.vocab = BondVocab.load(vocab_path)

    def features(self, mol: Chem.Mol) -> BondFeatures:
        bonds: list[Chem.Bond] = mol.GetBonds()

        scalar = initialize_feature(len(bonds), self.num_features())
        bond_labels = torch.tensor(
            [self.vocab[bond.GetBondType()] for bond in bonds],
            dtype=torch.long,
        )
        scalar[:, : len(self.vocab)] = F.one_hot(
            bond_labels, len(self.vocab)
        ).to(scalar)
        for i, bond in enumerate(bonds):
            self._one_bond_scalar(bond, scalar[i])

        return BondFeatures(
            scalar,
            torch.tensor(
                [
                    [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]
                    for bond in bonds
                ],
                dtype=torch.long,
            ),
        )

    def _one_bond_scalar(self, bond: Chem.Bond, output: torch.Tensor):
        output[len(self.vocab)] = 1.0 if bond.GetIsAromatic() else 0.0
        output[len(self.vocab) + 1 + stereo_to_num(bond.GetStereo())] = 1

    def num_features(self):
        return len(self.vocab) + 4


class Bond3DFeaturizer(AbstractBondFeaturizer):
    """Like the 2-D featurizer plus the bond length read from the conformer."""

    def __init__(self, vocab_path: Path):
        self.vocab = BondVocab.load(vocab_path)

    def features(self, mol: Chem.Mol) -> BondFeatures:
        bonds: list[Chem.Bond] = mol.GetBonds()
        conf = mol.GetConformer()

        bond_labels = torch.tensor(
            [self.vocab[bond.GetBondType()] for bond in bonds],
            dtype=torch.long,
        )
        scalar = initialize_feature(len(bonds), self.num_features())
        scalar[:, : len(self.vocab)] = F.one_hot(
            bond_labels, len(self.vocab)
        ).to(scalar)
        for i, bond in enumerate(bonds):
            self._one_bond_scalar(conf, bond, scalar[i])

        bond_idxs = torch.tensor(
            [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in bonds],
            dtype=torch.long,
        )

        return BondFeatures(scalar, bond_idxs)

    def _one_bond_scalar(
        self,
        conf: Chem.Conformer,
        bond: Chem.Bond,
        output: torch.Tensor,
    ):
        output[len(self.vocab)] = 1.0 if bond.GetIsAromatic() else 0.0
        output[len(self.vocab) + 1] = rdMolTransforms.GetBondLength(
            conf,
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
        )
        output[len(self.vocab) + 2 + stereo_to_num(bond.GetStereo())] = 1

    def num_features(self):
        return len(self.vocab) + 5
