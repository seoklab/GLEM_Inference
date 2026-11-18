"""mmCIF input for GLEM-X: parse with gmol-base, pick the target ligand and build its complex.

embed_cif takes the target from the file by label_asym_id. embed_structure
takes it from a separate SDF or RDKit Mol in the structure's frame and first
removes problem chains and atoms from the structure. PDB files are refused.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from gmol.base.data.mmcif import MolType
from gmol.base.data.mmcif.filter import (
    remove_all_unknown_chains,
    remove_clashing_chains,
    remove_leaving_atoms,
    remove_min_resolved_chains,
    remove_non_ccd_atoms,
    remove_waters,
)
from gmol.base.data.mmcif.input import build_input, load_ccd_dict_json, load_mmcif_single, mmcif_assemblies
from rdkit import Chem

from .complexes import ComplexMembers, Member, build_complex, structure_from_input

_PDB_SUFFIXES = (".pdb", ".ent", ".pdb.gz", ".ent.gz")


def load_ccd(path: str | Path) -> dict:
    """Chemical Component Dictionary from a gzipped gmol-base JSON file."""
    return load_ccd_dict_json(Path(path))


def _check_mmcif_path(path: Path) -> Path:
    """Return path if it names an existing mmCIF file; refuse PDB files."""
    if path.name.lower().endswith(_PDB_SUFFIXES):
        raise ValueError(
            f"{path.name}: PDB files are not supported; convert the structure to mmCIF "
            "(for example with the RCSB or gemmi tools) and pass the .cif file."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")
    return path


def _read_mmcif(path: Path):
    """gmol-base metadata of an mmCIF file; a .gz file is decompressed to a temporary copy first."""
    if path.suffix.lower() != ".gz":
        return load_mmcif_single(path)
    import gzip
    import shutil

    with tempfile.TemporaryDirectory(prefix="glemx_cif_") as tmp:
        plain = Path(tmp) / path.name[:-3]
        with gzip.open(path, "rb") as src, plain.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        return load_mmcif_single(plain)


def _pdb_id(path: Path) -> str:
    """File name without .cif / .mmcif / .gz suffixes."""
    name = path.name
    for suffix in (".gz", ".cif", ".mmcif"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name


def complex_from_cif(
    cif_path: str | Path,
    target_chain_id: str,
    ccd: dict,
    builder_3d,
    target_comp_id: str | None = None,
    threshold_dist: float = 7.0,
    max_context: int | None = 48,
) -> ComplexMembers:
    """Complex around the ligand with label_asym_id target_chain_id in an mmCIF file.

    A chain id also matches "<id>_<n>" copies. target_comp_id only appears in
    the error message. Ligands without coordinates and water are not context.
    """
    cif_path = _check_mmcif_path(Path(cif_path))
    metadata = _read_mmcif(cif_path)
    assemblies = mmcif_assemblies(metadata, ccd)
    if not assemblies:
        raise ValueError(f"No assemblies found in {cif_path}.")
    base_input = build_input(assemblies[0], ccd, split_modified=False)

    def matches(chain_id: str) -> bool:
        return chain_id == target_chain_id or chain_id.startswith(target_chain_id + "_")

    target_base_idx = next((i for i, lig in enumerate(base_input.ligands) if matches(lig.chain_id)), None)
    if target_base_idx is None:
        listing = "\n".join(
            f"  [{i}] chain={lig.chain_id}, smi={lig.smiles[:50]}" for i, lig in enumerate(base_input.ligands)
        )
        comp = f", comp_id={target_comp_id!r}" if target_comp_id else ""
        raise ValueError(
            f"Could not find ligand with chain_id={target_chain_id!r}{comp} in {cif_path}. "
            f"Available ligands:\n{listing}"
        )

    survived, target_idx = 0, None
    for i, lig in enumerate(base_input.ligands):
        if np.isnan(lig.atom_coords).all():
            continue
        if i == target_base_idx:
            target_idx = survived
            break
        survived += 1
    if target_idx is None:
        raise ValueError(f"Target ligand (chain={target_chain_id}) has all-NaN coordinates and was filtered out.")

    kept, new_target_idx, survived = [], None, 0
    for lig in base_input.ligands:
        if np.isnan(lig.atom_coords).all():
            continue
        is_target = survived == target_idx
        core = lig.smiles.split("|")[0].strip()
        is_water = set(core.replace(".", "")) <= {"O"}
        if is_target or not is_water:
            if is_target:
                new_target_idx = len(kept)
            kept.append(lig)
        survived += 1
    if new_target_idx is not None:
        target_idx = new_target_idx
    base_input.ligands = kept

    structure = structure_from_input(base_input, pdb_id=_pdb_id(cif_path))
    return build_complex(structure, target_idx, builder_3d, threshold_dist, max_context)


def read_target_ligand(target) -> Chem.Mol:
    """Target ligand as a Mol with a conformer: the first record of an SDF file, or a Mol as given."""
    if isinstance(target, Chem.Mol):
        mol = Chem.Mol(target)
    else:
        path = Path(target)
        if not path.is_file():
            raise FileNotFoundError(f"Target ligand file not found: {path}")
        mol = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)[0]
        if mol is None:
            raise ValueError(f"Failed to read SDF: {path}")
    if mol.GetNumConformers() == 0:
        raise ValueError("The target ligand needs 3-D coordinates in the structure's frame.")
    return mol


def complex_from_structure(
    structure_path: str | Path,
    target_ligand,
    ccd: dict,
    builder_3d,
    threshold_dist: float = 7.0,
    max_context: int | None = 48,
) -> ComplexMembers:
    """Complex around an external ligand placed in the frame of an mmCIF structure without it.

    Chains with too few resolved residues, water, unknown chains, clashing
    chains, atoms missing from the CCD and leaving atoms are removed first.
    """
    path = _check_mmcif_path(Path(structure_path))
    metadata = _read_mmcif(path)
    assemblies = mmcif_assemblies(metadata, ccd)
    if not assemblies:
        raise ValueError(f"No assemblies found in {structure_path}.")
    assembly = assemblies[0]
    mask = remove_min_resolved_chains(assembly)
    mask |= remove_waters(assembly)
    mask |= remove_all_unknown_chains(assembly)
    mask |= remove_clashing_chains(assembly)
    mask |= remove_non_ccd_atoms(assembly, ccd)
    mask |= remove_leaving_atoms(assembly, ccd)
    base_input = build_input(assembly.filter(~mask), ccd, split_modified=False)

    structure = structure_from_input(base_input, pdb_id=path.stem)
    mol = read_target_ligand(target_ligand)
    try:
        smiles = Chem.MolToCXSmiles(mol)
    except Exception:
        smiles = Chem.MolToCXSmiles(mol, isomericSmiles=False)
    structure.ligands.insert(0, Member(mol=mol, smiles=smiles, mol_type=MolType.Ligand, unresolved_atom_idxs=[], complex_member_idx=0))
    return build_complex(structure, 0, builder_3d, threshold_dist, max_context)
