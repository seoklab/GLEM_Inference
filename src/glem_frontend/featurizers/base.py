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
    scalar: torch.Tensor
    vector: torch.Tensor


class AbstractAtomFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> AtomFeatures:
        pass


@dataclass
class BondFeatures:
    scalar: torch.Tensor
    bond_idxs: torch.Tensor


class AbstractBondFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> BondFeatures:
        pass


@dataclass
class FragmentFeatures:
    scalar: torch.Tensor
    vector: torch.Tensor

    fragments: list[list[int]]
    fragment_labels: torch.Tensor


class AbstractFragFeaturizer(AbstractFeaturizer):
    @abstractmethod
    def features(self, mol: Chem.Mol) -> FragmentFeatures:
        pass


@dataclass
class MolFeatures:
    scalar: torch.Tensor
    vector: torch.Tensor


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
