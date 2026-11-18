"""Feature containers and featurizer interfaces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from rdkit import Chem


class AbstractFeaturizer(ABC):
    @abstractmethod
    def num_features(self) -> int:
        pass


@dataclass
class AtomFeatures:
    scalar: torch.Tensor  # shape: (num_atoms, num_features)
    vector: torch.Tensor  # shape: (num_atoms, 3)


class AbstractAtomFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> AtomFeatures:
        pass


@dataclass
class BondFeatures:
    scalar: torch.Tensor  # shape: (num_bonds, num_features)
    bond_idxs: torch.Tensor  # shape: (num_bonds, 2)


class AbstractBondFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> BondFeatures:
        pass


@dataclass
class FragmentFeatures:
    scalar: torch.Tensor  # shape: (num_frags, num_features)
    vector: torch.Tensor  # shape: (num_frags, 3)

    fragments: list[list[int]]
    fragment_labels: torch.Tensor


class AbstractFragFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> FragmentFeatures:
        pass


@dataclass
class MolFeatures:
    scalar: torch.Tensor  # shape: (num_features,)
    vector: torch.Tensor  # shape: (3,)


class AbstractMolFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> MolFeatures:
        pass


def initialize_feature(
    *dims: int,
    dtype=torch.float32,
    device="cpu",
) -> torch.Tensor:
    return torch.zeros(dims, dtype=dtype, device=device)
