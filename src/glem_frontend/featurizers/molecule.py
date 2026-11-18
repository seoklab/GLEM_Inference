"""Molecule-level featurizers for the 2-D and the 3-D graph."""

import torch
from rdkit import Chem

from .base import AbstractMolFeaturizer, MolFeatures, initialize_feature
from .physicochem import PROPS2FUNC

__all__ = ["BaselineMolFeaturizer", "Mol3DFeaturizer"]


class BaselineMolFeaturizer(AbstractMolFeaturizer):
    """No descriptors; the molecule node of the 2-D graph sits at the origin."""

    def features(self, mol: Chem.Mol):
        return MolFeatures(
            initialize_feature(self.num_features()), initialize_feature(3)
        )

    def num_features(self):
        return 0


class Mol3DFeaturizer(AbstractMolFeaturizer):
    """Named physicochemical descriptors; position is the mean atom position."""

    def __init__(self, props_list: list[str]):
        self.descriptors = []
        for prop in props_list:
            self.descriptors.append(PROPS2FUNC[prop])

    def features(self, mol: Chem.Mol):
        feat = initialize_feature(self.num_features())
        Chem.AssignStereochemistryFrom3D(mol)
        for i, descriptor in enumerate(self.descriptors):
            feat[i] = descriptor(mol)

        pos = torch.tensor(
            mol.GetConformer().GetPositions(),
            dtype=torch.float32,
        )
        cntr = torch.mean(pos, dim=0)

        return MolFeatures(feat, cntr)

    def num_features(self):
        return len(self.descriptors)
