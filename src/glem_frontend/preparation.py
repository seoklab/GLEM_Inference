"""Input preparation: SMILES, structure files or RDKit Mol objects -> flat network inputs."""

from __future__ import annotations

import gzip
import logging
import re
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from rdkit import Chem
from torch import Tensor

from . import featurizers
from .batching import MolBatchInfo, build_flat_inputs
from .contract import INPUT_NAMES
from .fragmentation import BricsFragmentation
from .graph import HierGraph, MolMetadata, MolToHierGraph
from .random_walk import RandomWalkPE
from .rdkit_utils import generate_conformer_seeded, smi2mol

logger = logging.getLogger(__name__)

_VOCAB_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_ATOM_VOCAB = _VOCAB_DIR / "atom_vocab.yml"
DEFAULT_BOND_VOCAB = _VOCAB_DIR / "bond_vocab.yml"
DEFAULT_FRAG_VOCAB = _VOCAB_DIR / "brics_vocab.yml"

_DEFAULT_PHYSICHEM_PROPS = [
    "asphericity",
    "molwt",
    "numAliRings",
    "numAmideBonds",
    "numAroRings",
    "numAtomStereocenters",
    "numHBA",
    "numHBD",
    "numHeavyAtoms",
    "numHeteroatoms",
    "numHeterocycles",
    "numRotBonds",
    "pbf",
    "rog",
    "TPSA",
    "logP",
]


@dataclass
class PreparedMolecule:
    """Graphs and metadata of one molecule, before batching."""

    graph_2d: HierGraph
    graph_3d: HierGraph
    metadata_2d: MolMetadata
    metadata_3d: MolMetadata


@dataclass
class PreparedBatch:
    """The 36 flat network input tensors of one batch, plus batch information."""

    flat_inputs: "OrderedDict[str, Tensor]"
    info: MolBatchInfo

    def to(self, device: str | torch.device) -> "PreparedBatch":
        self.flat_inputs = OrderedDict(
            (k, v.to(device)) for k, v in self.flat_inputs.items()
        )
        self.info = self.info.to(device)
        return self

    def as_tuple(self) -> tuple[Tensor, ...]:
        """The input tensors in positional order."""
        return tuple(self.flat_inputs[name] for name in INPUT_NAMES)


def default_vocab_paths() -> tuple[Path, Path, Path]:
    """Return the packaged (atom, bond, fragment) vocabulary paths.

    Raises FileNotFoundError when a packaged vocabulary file is missing.
    """
    paths = (DEFAULT_ATOM_VOCAB, DEFAULT_BOND_VOCAB, DEFAULT_FRAG_VOCAB)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Default vocabularies not found: "
            + ", ".join(missing)
            + ". Pass atom_vocab_path, bond_vocab_path and frag_vocab_path "
            "explicitly."
        )
    return paths


def build_graph_converters(
    atom_vocab_path: str | Path,
    bond_vocab_path: str | Path,
    frag_vocab_path: str | Path,
    physichem_props: list[str] | None = None,
    frag_fp_dim: int = 512,
    walk_length: int = 20,
) -> tuple[MolToHierGraph, MolToHierGraph, RandomWalkPE]:
    """Build the 2-D and 3-D graph builders and the positional-encoding transform.

    The defaults (16 descriptors, 512-bit fragment fingerprints, walk length
    20) are the ones the network expects.
    """
    av = Path(atom_vocab_path)
    bv = Path(bond_vocab_path)
    fv = Path(frag_vocab_path)
    if physichem_props is None:
        physichem_props = list(_DEFAULT_PHYSICHEM_PROPS)

    mol2graph2D = MolToHierGraph(
        featurizers.BaselineAtomFeaturizer(av),
        featurizers.Bond2DFeaturizer(bv),
        featurizers.BaselineFragFeaturizer(
            BricsFragmentation(fv), frag_fp_dim
        ),
        featurizers.BaselineMolFeaturizer(),
    )
    mol2graph3D = MolToHierGraph(
        featurizers.Atom3DFeaturizer(av),
        featurizers.Bond3DFeaturizer(bv),
        featurizers.Frag3DFeaturizer(BricsFragmentation(fv), frag_fp_dim),
        featurizers.Mol3DFeaturizer(physichem_props),
    )
    transform = RandomWalkPE(walk_length)
    return mol2graph2D, mol2graph3D, transform


def _read_mol2_records(text: str) -> list[Chem.Mol | None]:
    """Parse every @<TRIPOS>MOLECULE record of a mol2 text.

    Returns one entry per record in file order, None where RDKit rejected
    the record.
    """
    # ``^`` stops a tag inside a name from splitting; element 0 is header.
    at_tag = r"^(?=@<TRIPOS>MOLECULE)"
    blocks = re.split(at_tag, text, flags=re.MULTILINE)
    if blocks and not blocks[0].startswith("@<TRIPOS>MOLECULE"):
        blocks.pop(0)
    return [
        Chem.MolFromMol2Block(b, sanitize=True, removeHs=True) for b in blocks
    ]


def _derived_records(mols: list[Chem.Mol]) -> list[int]:
    """Indices of molecules that carry an unpaired electron.

    RDKit adds one when it has to resolve an unfilled valence, as in a
    hydrogen-stripped file. A heuristic: it also fires on a genuine radical.
    """
    return [
        i
        for i, mol in enumerate(mols)
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    ]


def read_mol_file(path: str | Path, *, strict: bool = False) -> list[Chem.Mol]:
    """Read every record of a .sdf / .sd / .mol / .mol2 file (optionally .gz).

    Unparsable records are skipped with a warning. strict=True also skips
    records flagged by _derived_records instead of only warning about them.
    Raises FileNotFoundError for a missing file and ValueError for an
    unsupported extension or when no record survives.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")

    suffixes = (".sdf", ".sd", ".mol", ".mol2")
    name = path.name.lower()
    gzipped = name.endswith(tuple(f"{x}.gz" for x in suffixes))
    if not gzipped and path.suffix.lower() not in suffixes:
        raise ValueError(
            f"Unsupported structure file {path.name!r}; supported "
            f"extensions are {', '.join(suffixes)} (optionally "
            "gzipped). PDB is not supported because its bond orders are "
            "inferred from geometry rather than read, which silently "
            "corrupts the bond features -- convert to SDF first."
        )

    try:
        if name.removesuffix(".gz").endswith(".mol2"):
            with gzip.open(path, "rt") if gzipped else path.open() as stream:
                records = _read_mol2_records(stream.read())
        elif gzipped:
            with gzip.open(path) as stream:
                records = list(
                    Chem.ForwardSDMolSupplier(
                        stream, removeHs=True, sanitize=True
                    )
                )
        else:
            records = list(
                Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
            )
    # A corrupt gzip raises decode errors on mol2, SystemError on SDF.
    except (
        OSError,
        EOFError,
        UnicodeDecodeError,
        zlib.error,
        SystemError,
    ) as exc:
        raise ValueError(f"Failed to read any molecule from: {path}") from exc

    kept = [i for i, m in enumerate(records) if m is not None]
    mols = [records[i] for i in kept]
    failed = [i for i, m in enumerate(records) if m is None]

    if failed:
        logger.warning(
            "read_mol_file: skipped %d unparsable record(s) %s in %s.",
            len(failed),
            failed[:10],
            path,
        )

    derived = _derived_records(mols)
    if derived:
        logger.warning(
            "read_mol_file: %s: record(s) %s have an unpaired electron "
            "(structure derived, not read).%s",
            path,
            [kept[i] for i in derived][:10],
            " Skipped (strict)." if strict else "",
        )
        if strict:
            drop = set(derived)
            mols = [m for i, m in enumerate(mols) if i not in drop]

    if not mols:
        raise ValueError(f"Failed to read any molecule from: {path}")
    return mols


class InputPreparator:
    """Converts SMILES, structure files or RDKit Mol objects into network inputs.

    conformer_seed and strict are defaults that each call can override.
    use_conf_gen=False zeroes the 3-D graph's node features, positions and
    edge features; use_physichem=False zeroes the descriptor tensor.
    """

    def __init__(
        self,
        mol2graph2D: MolToHierGraph,
        mol2graph3D: MolToHierGraph,
        transform: Callable[[HierGraph], HierGraph] | None = None,
        conformer_seed: int | None = None,
        strict: bool = False,
        use_conf_gen: bool = True,
        use_physichem: bool = True,
    ):
        self.mol2graph2D = mol2graph2D
        self.mol2graph3D = mol2graph3D
        self.transform = transform
        self.conformer_seed = conformer_seed
        self.strict = strict
        self.use_conf_gen = use_conf_gen
        self.use_physichem = use_physichem

    def _make_conformer(
        self, mol: Chem.Mol, conformer_seed: int | None = None
    ) -> Chem.Mol:
        """Overrides ``self.conformer_seed`` when given."""
        return generate_conformer_seeded(
            mol,
            self.conformer_seed if conformer_seed is None else conformer_seed,
        )

    def _normalize_to_mols(
        self,
        inp: Chem.Mol | str | Path,
        input_type: str,
        conformer_seed: int | None = None,
        strict: bool | None = None,
    ) -> list[Chem.Mol]:
        """Convert one input to RDKit Mol objects that carry a 3-D conformer.

        A structure file may hold several records; SMILES and Mol inputs
        always give one element.
        """
        if input_type == "mol":
            mol = Chem.Mol(inp)
            if any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
                raise ValueError(
                    "embed_mols requires heavy-atom molecules without explicit hydrogen "
                    "atoms; remove hydrogens and assign stereochemistry before calling."
                )
            if mol.GetNumConformers() == 0:
                generated = self._make_conformer(mol, conformer_seed)
                mol.AddConformer(Chem.Conformer(generated.GetConformer()), assignId=True)
            return [mol]
        if input_type == "smiles":
            return [self._make_conformer(smi2mol(str(inp)), conformer_seed)]
        if input_type == "sdf":
            return read_mol_file(
                inp, strict=self.strict if strict is None else strict
            )
        raise ValueError(
            f"Unknown input_type={input_type!r}. "
            "Choose from 'mol', 'smiles', 'sdf'."
        )

    def mol_to_graphs(self, mol: Chem.Mol) -> PreparedMolecule:
        """Build the 2-D and 3-D graphs and metadata of one molecule."""
        hier_g_2d, metadata_2d = self.mol2graph2D(mol)
        hier_g_3d, metadata_3d = self.mol2graph3D(mol)

        if not self.use_conf_gen:
            hier_g_3d.x = torch.zeros_like(hier_g_3d.x)
            hier_g_3d.pos = torch.zeros_like(hier_g_3d.pos)
            hier_g_3d.edge_attr = torch.zeros_like(hier_g_3d.edge_attr)
        if not self.use_physichem:
            metadata_3d.physicochem = torch.zeros_like(metadata_3d.physicochem)

        if self.transform is not None:
            hier_g_2d = self.transform(hier_g_2d)
            hier_g_3d = self.transform(hier_g_3d)
        return PreparedMolecule(hier_g_2d, hier_g_3d, metadata_2d, metadata_3d)

    def featurize_molecules(
        self,
        ligands: Sequence[Chem.Mol | str | Path],
        input_type: str = "mol",
        conformer_seed: int | None = None,
        strict: bool | None = None,
    ) -> list[PreparedMolecule]:
        """Featurize every molecule of ligands, in order, without batching.

        input_type is "smiles", "sdf" (any file read_mol_file accepts) or
        "mol". A multi-record file contributes one entry per record.
        """
        molecules: list[PreparedMolecule] = []
        for lig in ligands:
            for mol in self._normalize_to_mols(
                lig, input_type, conformer_seed, strict
            ):
                molecules.append(self.mol_to_graphs(mol))
        return molecules

    @staticmethod
    def collate(molecules: Sequence[PreparedMolecule]) -> PreparedBatch:
        """Batch featurized molecules into the flat network inputs."""
        if any(
            m.graph_2d.pos_enc is None or m.graph_3d.pos_enc is None
            for m in molecules
        ):
            raise ValueError(
                "Graphs carry no positional encoding; build the preparator "
                "with transform=RandomWalkPE(20)."
            )
        flat, info = build_flat_inputs(
            [m.graph_2d for m in molecules],
            [m.graph_3d for m in molecules],
            [m.metadata_2d for m in molecules],
            [m.metadata_3d for m in molecules],
        )
        return PreparedBatch(flat, info)

    def prepare_molecules(
        self,
        ligands: Sequence[Chem.Mol | str | Path],
        input_type: str = "mol",
        conformer_seed: int | None = None,
        strict: bool | None = None,
    ) -> PreparedBatch:
        """Featurize and batch ligands into one PreparedBatch.

        Every molecule gets the same conformer seed, so a conformer does not
        depend on its position. With input_type="sdf" the batch may hold more
        molecules than ligands has elements, or fewer under strict.
        """
        return self.collate(
            self.featurize_molecules(ligands, input_type, conformer_seed, strict)
        )
