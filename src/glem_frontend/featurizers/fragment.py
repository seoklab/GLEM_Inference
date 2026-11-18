"""Fragment featurizers for the 2-D and the 3-D graph."""

import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from ..fragmentation import AbstractMolFragment
from ..rdkit_utils import smi2mol
from .base import AbstractFragFeaturizer, FragmentFeatures, initialize_feature

__all__ = ["BaselineFragFeaturizer", "Frag3DFeaturizer"]


def _fragment_scalar(fp_generator, mol: Chem.Mol, frag: list[int], output: torch.Tensor) -> None:
    """Write the exact mass and Morgan fingerprint of one fragment into output.

    The fragment is written as aromatic (non-Kekule) SMILES and re-read with
    every sanitization step except kekulization.
    """
    frag_smi = Chem.MolFragmentToSmiles(mol, frag, kekuleSmiles=False)
    frag_mol = smi2mol(frag_smi, sanitize=False)
    flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
    Chem.SanitizeMol(frag_mol, sanitizeOps=flags)
    frag_mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(frag_mol)
    output[0] = Descriptors.ExactMolWt(frag_mol)
    fp = fp_generator.GetFingerprint(frag_mol)
    output[1:] = torch.tensor(fp, dtype=torch.float32)


class BaselineFragFeaturizer(AbstractFragFeaturizer):
    """Exact mass and Morgan fingerprint of each fragment; positions are zero."""

    def __init__(self, mol_fragment: AbstractMolFragment, fp_dim: int = 1024):
        self.decomposer = mol_fragment
        self.fp_dim = fp_dim
        self.fp_generator = AllChem.GetMorganGenerator(radius=2, fpSize=fp_dim)

    def features(self, mol) -> FragmentFeatures:
        fragments, labels = self.decomposer.get_fragments(mol)

        scalar = initialize_feature(len(fragments), self.num_features())
        for frag, row in zip(fragments, scalar):
            self._single_fragment_scalar(mol, frag, row)

        vector = initialize_feature(len(fragments), 3)

        return FragmentFeatures(scalar, vector, fragments, labels)

    def _single_fragment_scalar(
        self,
        mol: Chem.Mol,
        frag: list[int],
        output: torch.Tensor,
    ) -> None:
        _fragment_scalar(self.fp_generator, mol, frag, output)

    def num_features(self):
        return 1 + self.fp_dim


class Frag3DFeaturizer(AbstractFragFeaturizer):
    """Exact mass and Morgan fingerprint of each fragment; position is the mean atom position."""

    def __init__(
        self,
        mol_fragment: AbstractMolFragment,
        fp_dim: int = 1024,
        ignore_nan: bool = True,
    ):
        self.decomposer = mol_fragment
        self.fp_dim = fp_dim
        self.fp_generator = AllChem.GetMorganGenerator(radius=2, fpSize=fp_dim)
        self.ignore_nan = ignore_nan

    def features(self, mol) -> FragmentFeatures:
        fragments, labels = self.decomposer.get_fragments(mol)

        scalar = initialize_feature(len(fragments), self.num_features())
        for frag, row in zip(fragments, scalar):
            self._single_fragment_scalar(mol, frag, row)

        conf = mol.GetConformer()
        vector = torch.stack(
            [self._single_fragment_vector(conf, frag) for frag in fragments]
        )

        return FragmentFeatures(scalar, vector, fragments, labels)

    def _single_fragment_scalar(
        self,
        mol: Chem.Mol,
        frag: list[int],
        output: torch.Tensor,
    ) -> None:
        _fragment_scalar(self.fp_generator, mol, frag, output)

    def _single_fragment_vector(
        self,
        conf: Chem.Conformer,
        frag: list[int],
    ) -> torch.Tensor:
        if self.ignore_nan:
            pos = torch.tensor(
                [
                    crd
                    for idx in frag
                    if not torch.tensor(crd := conf.GetAtomPosition(idx))
                    .isnan()
                    .any()
                ],
                dtype=torch.float32,
            )
            if len(pos) == 0:
                return torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        else:
            pos = torch.tensor(
                [conf.GetAtomPosition(idx) for idx in frag],
                dtype=torch.float32,
            )
        pos = torch.mean(pos, dim=0)
        return pos

    def num_features(self):
        return 1 + self.fp_dim
