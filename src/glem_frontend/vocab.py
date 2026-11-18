"""Atom, bond and fragment vocabularies read from YAML files."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from rdkit.Chem import BondType


@dataclass
class AtomVocab:
    """Maps an atomic number to a label; unlisted elements map to <UNK>."""

    special_tokens: dict[str, int]
    elements: dict[int, int]

    unknown: int = field(init=False)

    def __post_init__(self):
        self.unknown = self.special_tokens["<UNK>"]

    @classmethod
    def load(cls, path: Path) -> "AtomVocab":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def __len__(self):
        return len(self.special_tokens) + len(self.elements)

    def __getitem__(self, key: int) -> int:
        return self.elements.get(key, self.unknown)


@dataclass
class BondVocab:
    """Maps an RDKit bond type to a label; unlisted types map to <UNK>."""

    special_tokens: dict[str, int]
    elements: dict[BondType, int]

    unknown: int = field(init=False)

    def __post_init__(self):
        self.unknown = self.special_tokens["<UNK>"]

    @classmethod
    def load(cls, path: Path) -> "BondVocab":
        with open(path) as f:
            data: dict[str, dict[str, int]] = yaml.safe_load(f)
        elements: dict[BondType, int] = {
            getattr(BondType, key): val
            for key, val in data["elements"].items()
        }
        return cls(special_tokens=data["special_tokens"], elements=elements)

    def __len__(self):
        return len(self.special_tokens) + len(self.elements)

    def __getitem__(self, key: BondType) -> int:
        return self.elements.get(key, self.unknown)


@dataclass
class FragmentVocab:
    """Maps a fragment SMILES to a label; label 0 is padding, the last is <UNK>."""

    special_tokens: dict[str, int]
    fragments: dict[str, int]

    padding: int = field(init=False)
    unknown: int = field(init=False)

    def __post_init__(self):
        self.padding = self.special_tokens["<PAD>"]
        self.unknown = self.special_tokens["<UNK>"]

    @classmethod
    def from_fragments(
        cls,
        fragments: list[str],
    ) -> "FragmentVocab":
        fragments_dict = {
            fragment: i for i, fragment in enumerate(fragments, 1)
        }
        special_tokens = {"<PAD>": 0, "<UNK>": len(fragments_dict)}

        return cls(special_tokens, fragments_dict)

    @classmethod
    def load(cls, path: Path) -> "FragmentVocab":
        """Read a YAML file holding either the two dicts or a plain fragment list."""
        with open(path) as f:
            data = yaml.safe_load(f)

        if isinstance(data, dict):
            return cls(**data)

        if not isinstance(data, list):
            raise ValueError("Invalid data format")

        return cls.from_fragments(data)

    def __len__(self):
        return len(self.special_tokens) + len(self.fragments)

    def __getitem__(self, key: str) -> int:
        return self.fragments.get(key, self.unknown)
