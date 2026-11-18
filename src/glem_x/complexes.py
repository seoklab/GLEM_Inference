"""Complexes for GLEM-X: members, context selection and inter-molecular bonds.

A complex is one target ligand followed by its context molecules: nearby
polymer residues first, then nearby non-polymer ligands. Structure input is
read with gmol-base, which this module imports; install the glemx extra.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import isnan

import numpy as np
import torch
from gmol.base import const
from gmol.base.data.mmcif import MolType
from gmol.base.data.mmcif.input import BondClass, BondOrder, chain_type_to_constants
from rdkit import Chem
from scipy.spatial import cKDTree
from torch import Tensor
from torch.nn import functional as F

from glem_frontend.featurizers.bond import stereo_to_num
from glem_frontend.graph import MolToHierGraph

# Peptide or phosphodiester bonds longer than this (in Angstrom) are not added.
MAX_BACKBONE_BOND_LENGTH = 2.2

# Residue templates as CX SMILES with mmCIF atom names (atom_id) per atom.
AA_RES_CXSMILES = {
    "ALA": "N[C@H](C=O)C |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB|",
    "ARG": "N[C@H](C=O)CCCNC(N)=[NH2+] |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD:7.atom_id.NE:8.atom_id.CZ:9.atom_id.NH1:10.atom_id.NH2|",
    "ASN": "N[C@H](C=O)CC(=O)N |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.OD1:7.atom_id.ND2|",
    "ASP": "N[C@H](C=O)CC(=O)O |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.OD1:7.atom_id.OD2|",
    "CYS": "N[C@H](C=O)CS |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.R:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.SG|",
    "GLN": "N[C@H](C=O)CCC(=O)N |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD:7.atom_id.OE1:8.atom_id.NE2|",
    "GLU": "N[C@H](C=O)CCC(=O)O |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD:7.atom_id.OE1:8.atom_id.OE2|",
    "GLY": "C(C=O)N |atomProp:0.atom_id.CA:1.atom_id.C:2.atom_id.O:3.atom_id.N|",
    "HIS": "N[C@H](Cc1c[nH]c[nH+]1)C=O |atomProp:0.atom_id.N:1.atom_id.CA:2.atom_id.CB:3.atom_id.CG:4.atom_id.CD2:5.atom_id.NE2:6.atom_id.CE1:7.atom_id.ND1:8.atom_id.C:9.atom_id.O|",
    "ILE": "N[C@H](C=O)[C@H](CC)C |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:4.absolute_config.S:5.atom_id.CG1:6.atom_id.CD1:7.atom_id.CG2|",
    "LEU": "N[C@H](C=O)CC(C)C |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD1:7.atom_id.CD2|",
    "LYS": "N[C@H](C=O)CCCC[NH3+] |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD:7.atom_id.CE:8.atom_id.NZ|",
    "MET": "N[C@H](C=O)CCSC |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.SD:7.atom_id.CE|",
    "PHE": "N[C@H](C=O)Cc1ccccc1 |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD1:7.atom_id.CE1:8.atom_id.CZ:9.atom_id.CE2:10.atom_id.CD2|",
    "PRO": "N1[C@H](C=O)CCC1 |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD|",
    "SER": "N[C@H](C=O)CO |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.OG|",
    "THR": "N[C@H](C=O)[C@H](O)C |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:4.absolute_config.R:5.atom_id.OG1:6.atom_id.CG2|",
    "TRP": "N[C@H](C=O)Cc1c[nH]c2c1cccc2 |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD1:7.atom_id.NE1:8.atom_id.CE2:9.atom_id.CD2:10.atom_id.CE3:11.atom_id.CZ3:12.atom_id.CH2:13.atom_id.CZ2|",
    "TYR": "N[C@H](C=O)Cc1ccc(O)cc1 |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG:6.atom_id.CD1:7.atom_id.CE1:8.atom_id.CZ:9.atom_id.OH:10.atom_id.CE2:11.atom_id.CD2|",
    "VAL": "N[C@H](C=O)C(C)C |atomProp:0.atom_id.N:1.atom_id.CA:1.absolute_config.S:2.atom_id.C:3.atom_id.O:4.atom_id.CB:5.atom_id.CG1:6.atom_id.CG2|",
}
NUC_RES_CXSMILES = {
    "A": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O |atomProp:0.atom_id.N6:1.atom_id.C6:2.atom_id.N1:3.atom_id.C2:4.atom_id.N3:5.atom_id.C4:6.atom_id.C5:7.atom_id.N7:8.atom_id.C8:9.atom_id.N9:10.atom_id.C1':10.absolute_config.R:11.atom_id.O4':12.atom_id.C4':12.absolute_config.R:13.atom_id.C5':14.atom_id.O5':15.atom_id.P:16.atom_id.OP1:17.atom_id.OP3:18.atom_id.OP2:19.atom_id.C3':19.absolute_config.S:20.atom_id.O3':21.atom_id.C2':21.absolute_config.R:22.atom_id.O2'|",
    "C": "Nc1ccn([C@@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)n1 |atomProp:0.atom_id.N4:1.atom_id.C4:2.atom_id.C5:3.atom_id.C6:4.atom_id.N1:5.atom_id.C1':5.absolute_config.R:6.atom_id.O4':7.atom_id.C4':7.absolute_config.R:8.atom_id.C5':9.atom_id.O5':10.atom_id.P:11.atom_id.OP1:12.atom_id.OP3:13.atom_id.OP2:14.atom_id.C3':14.absolute_config.S:15.atom_id.O3':16.atom_id.C2':16.absolute_config.R:17.atom_id.O2':18.atom_id.C2:19.atom_id.O2:20.atom_id.N3|",
    "G": "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1 |atomProp:0.atom_id.N2:1.atom_id.C2:2.atom_id.N3:3.atom_id.C4:4.atom_id.C5:5.atom_id.N7:6.atom_id.C8:7.atom_id.N9:8.atom_id.C1':8.absolute_config.R:9.atom_id.O4':10.atom_id.C4':10.absolute_config.R:11.atom_id.C5':12.atom_id.O5':13.atom_id.P:14.atom_id.OP1:15.atom_id.OP3:16.atom_id.OP2:17.atom_id.C3':17.absolute_config.S:18.atom_id.O3':19.atom_id.C2':19.absolute_config.R:20.atom_id.O2':21.atom_id.C6:22.atom_id.O6:23.atom_id.N1|",
    "U": "O=c1ccn([C@@H]2O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1 |atomProp:0.atom_id.O4:1.atom_id.C4:2.atom_id.C5:3.atom_id.C6:4.atom_id.N1:5.atom_id.C1':5.absolute_config.R:6.atom_id.O4':7.atom_id.C4':7.absolute_config.R:8.atom_id.C5':9.atom_id.O5':10.atom_id.P:11.atom_id.OP1:12.atom_id.OP3:13.atom_id.OP2:14.atom_id.C3':14.absolute_config.S:15.atom_id.O3':16.atom_id.C2':16.absolute_config.R:17.atom_id.O2':18.atom_id.C2:19.atom_id.O2:20.atom_id.N3|",
    "N": "O=P(O)(O)OC[C@H]1OC[C@H](O)[C@@H]1O |atomProp:0.atom_id.OP1:1.atom_id.P:2.atom_id.OP3:3.atom_id.OP2:4.atom_id.O5':5.atom_id.C5':6.atom_id.C4':6.absolute_config.R:7.atom_id.O4':8.atom_id.C1':9.atom_id.C2':9.absolute_config.S:10.atom_id.O2':11.atom_id.C3':11.absolute_config.S:12.atom_id.O3'|",
    "DA": "Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](COP(=O)(O)O)O1 |atomProp:0.atom_id.N6:1.atom_id.C6:2.atom_id.N1:3.atom_id.C2:4.atom_id.N3:5.atom_id.C4:6.atom_id.C5:7.atom_id.N7:8.atom_id.C8:9.atom_id.N9:10.atom_id.C1':10.absolute_config.R:11.atom_id.C2':12.atom_id.C3':12.absolute_config.S:13.atom_id.O3':14.atom_id.C4':14.absolute_config.R:15.atom_id.C5':16.atom_id.O5':17.atom_id.P:18.atom_id.OP1:19.atom_id.OP3:20.atom_id.OP2:21.atom_id.O4'|",
    "DC": "Nc1ccn([C@H]2C[C@H](O)[C@@H](COP(=O)(O)O)O2)c(=O)n1 |atomProp:0.atom_id.N4:1.atom_id.C4:2.atom_id.C5:3.atom_id.C6:4.atom_id.N1:5.atom_id.C1':5.absolute_config.R:6.atom_id.C2':7.atom_id.C3':7.absolute_config.S:8.atom_id.O3':9.atom_id.C4':9.absolute_config.R:10.atom_id.C5':11.atom_id.O5':12.atom_id.P:13.atom_id.OP1:14.atom_id.OP3:15.atom_id.OP2:16.atom_id.O4':17.atom_id.C2:18.atom_id.O2:19.atom_id.N3|",
    "DG": "Nc1nc2c(ncn2[C@H]2C[C@H](O)[C@@H](COP(=O)(O)O)O2)c(=O)[nH]1 |atomProp:0.atom_id.N2:1.atom_id.C2:2.atom_id.N3:3.atom_id.C4:4.atom_id.C5:5.atom_id.N7:6.atom_id.C8:7.atom_id.N9:8.atom_id.C1':8.absolute_config.R:9.atom_id.C2':10.atom_id.C3':10.absolute_config.S:11.atom_id.O3':12.atom_id.C4':12.absolute_config.R:13.atom_id.C5':14.atom_id.O5':15.atom_id.P:16.atom_id.OP1:17.atom_id.OP3:18.atom_id.OP2:19.atom_id.O4':20.atom_id.C6:21.atom_id.O6:22.atom_id.N1|",
    "DT": "Cc1cn([C@H]2C[C@H](O)[C@@H](COP(=O)(O)O)O2)c(=O)[nH]c1=O |atomProp:0.atom_id.C7:1.atom_id.C5:2.atom_id.C6:3.atom_id.N1:4.atom_id.C1':4.absolute_config.R:5.atom_id.C2':6.atom_id.C3':6.absolute_config.S:7.atom_id.O3':8.atom_id.C4':8.absolute_config.R:9.atom_id.C5':10.atom_id.O5':11.atom_id.P:12.atom_id.OP1:13.atom_id.OP3:14.atom_id.OP2:15.atom_id.O4':16.atom_id.C2:17.atom_id.O2:18.atom_id.N3:19.atom_id.C4:20.atom_id.O4|",
    "DN": "O=P(O)(O)OC[C@H]1OCC[C@@H]1O |atomProp:0.atom_id.OP1:1.atom_id.P:2.atom_id.OP3:3.atom_id.OP2:4.atom_id.O5':5.atom_id.C5':6.atom_id.C4':6.absolute_config.R:7.atom_id.O4':8.atom_id.C1':9.atom_id.C2':9.absolute_config.S:10.atom_id.O2':11.atom_id.C3':11.absolute_config.S:12.atom_id.O3'|",
}
RES_CXSMILES = AA_RES_CXSMILES | NUC_RES_CXSMILES
RES_TEMPLATES = {name: Chem.MolFromSmiles(smi) for name, smi in RES_CXSMILES.items()}

# gmol-base residue-type index -> residue name; "X" marks an unknown residue.
RES_ORDER_TO_NAME = [
    *const.aa_restype_1to3.values(),
    "X",
    *const.rna_restype_1to3.values(),
    *const.dna_restype_1to3.values(),
]
# Residue name -> mmCIF atom names in gmol-base's per-residue coordinate layout.
RES_ATOM_ID_ORDER = (
    const.aa_restype_to_atom14
    | const.rna_restype_to_atom24
    | const.dna_restype_to_atom24
)


@dataclass
class Member:
    """One molecule of a complex with its conformer; NaN coordinates mark unresolved atoms."""

    mol: Chem.Mol
    smiles: str
    mol_type: MolType
    unresolved_atom_idxs: list[int]
    atom_id_to_atom_idx: dict[str, int] | None = None
    complex_member_idx: int = -1


@dataclass
class InputInterBond:
    """A covalent bond between two members, named by mmCIF atom names."""

    src: Member
    src_atom_id: str
    dst: Member
    dst_atom_id: str
    bond_class: BondClass
    bond_order: BondOrder
    bond_length: float

    @classmethod
    def between(cls, src, src_atom_id, dst, dst_atom_id, bond_class, bond_order) -> "InputInterBond":
        """Bond whose length is read from the two members' conformers; NaN if either atom is unresolved."""
        src_xyz = src.mol.GetConformer().GetAtomPosition(src.atom_id_to_atom_idx[src_atom_id])
        dst_xyz = dst.mol.GetConformer().GetAtomPosition(dst.atom_id_to_atom_idx[dst_atom_id])
        return cls(
            src=src,
            src_atom_id=src_atom_id,
            dst=dst,
            dst_atom_id=dst_atom_id,
            bond_class=bond_class,
            bond_order=bond_order,
            bond_length=float(np.linalg.norm(np.array(src_xyz) - np.array(dst_xyz))),
        )


@dataclass
class StructureInput:
    """Members read from one mmCIF assembly: ligands, polymer chains of residues, and covalent bonds."""

    ligands: list[Member]
    polymers: list[list[Member]]
    inter_bonds: list[InputInterBond] = field(default_factory=list)
    pdb_id: str = ""


@dataclass
class ComplexMembers:
    """Selected members (target first) with complex-level bonds and nearest-atom edges.

    Bonds and edges name atoms as (member index in the complex, atom index).
    """

    members: list[Member]
    inter_bonds: list[tuple[tuple[int, int], tuple[int, int], Tensor]]
    inter_graph_edges: list[tuple[tuple[int, int], tuple[int, int]]]
    num_polymer_residues: int = 0
    pdb_id: str = ""


def single_bond_attr(builder: MolToHierGraph, bond_type, is_aromatic: bool, bond_length: float, bond_stereo=None) -> Tensor:
    """3-D edge feature of one bond outside any molecule graph (15 values for the packaged vocabulary)."""
    featurizer = builder.bond_featurizer
    size = len(featurizer.vocab)
    scalar = torch.zeros(featurizer.num_features(), dtype=torch.float32)
    scalar[:size] = F.one_hot(torch.tensor(featurizer.vocab[bond_type], dtype=torch.long), num_classes=size).to(scalar)
    scalar[size] = 1.0 if is_aromatic else 0.0
    scalar[size + 1] = bond_length
    scalar[size + 2 + stereo_to_num(bond_stereo)] = 1
    edge_attr = torch.zeros(builder.edge_dim, dtype=torch.float32)
    edge_attr[: scalar.shape[0]] = scalar
    edge_attr[-4] = 1
    return edge_attr


def conformer_from_atom_ids(mol: Chem.Mol, atom_ids, atom_coords) -> tuple[Chem.Mol, dict[str, int]]:
    """Add a conformer placing each atom by its atom_id property; returns the Mol and atom_id -> index."""
    coord_index = {aid: idx for idx, aid in enumerate(atom_ids)}
    atom_id_to_idx: dict[str, int] = {}
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom in mol.GetAtoms():
        atom_id = atom.GetProp("atom_id")
        x, y, z = atom_coords[coord_index.get(atom_id)]
        conformer.SetAtomPosition(atom.GetIdx(), (float(x), float(y), float(z)))
        atom_id_to_idx[str(atom_id)] = atom.GetIdx()
    mol.AddConformer(conformer, assignId=True)
    return mol, atom_id_to_idx


def structure_from_input(base_input, pdb_id: str = "") -> StructureInput:
    """Members and covalent bonds from a gmol-base Input.

    Ligands and residues whose coordinates are all NaN, and unknown residues,
    are dropped. Bonds whose atoms cannot be found are skipped.
    """
    ligands: list[Member] = []
    ligand_keys = []
    chains: list[list[Member]] = []
    polymer_keys = []
    seen_chain_ids = set()
    for ligand in base_input.ligands:
        if np.isnan(ligand.atom_coords).all():
            continue
        mol, aid2idx = conformer_from_atom_ids(Chem.MolFromSmiles(ligand.smiles), ligand.atom_ids, ligand.atom_coords)
        ligands.append(Member(
            mol=mol,
            smiles=ligand.smiles,
            mol_type=MolType.Ligand,
            unresolved_atom_idxs=np.nonzero(np.isnan(ligand.atom_coords).any(axis=1))[0].tolist(),
            atom_id_to_atom_idx=aid2idx,
        ))
        ligand_keys.append((ligand.chain_id, 0))
        if ligand.chain_id in seen_chain_ids:
            raise ValueError(f"Duplicate ligand chain_id: {ligand.chain_id}")
        seen_chain_ids.add(ligand.chain_id)

    for chain in base_input.polymers:
        residues = []
        for i in range(len(chain)):
            if np.isnan(chain.atom_coords[i]).all():
                continue
            name = RES_ORDER_TO_NAME[chain.restype[i]]
            if name == "X":
                continue
            mol, aid2idx = conformer_from_atom_ids(
                Chem.Mol(RES_TEMPLATES[name]),
                np.array(RES_ATOM_ID_ORDER[name], dtype=np.str_),
                chain.atom_coords[i],
            )
            residues.append(Member(
                mol=mol,
                smiles=RES_CXSMILES[name],
                mol_type=chain.mol_type,
                unresolved_atom_idxs=np.nonzero(np.isnan(mol.GetConformer().GetPositions()).any(axis=1))[0].tolist(),
                atom_id_to_atom_idx=aid2idx,
            ))
            polymer_keys.append((chain.chain_id, i))
            if chain.chain_id in seen_chain_ids:
                raise ValueError(f"Duplicate polymer chain_id: {chain.chain_id}")
        seen_chain_ids.add(chain.chain_id)
        chains.append(residues)

    all_residues = [res for residues in chains for res in residues]

    def lookup(key):
        if key in ligand_keys:
            return ligands[ligand_keys.index(key)]
        if key in polymer_keys:
            return all_residues[polymer_keys.index(key)]
        return None

    bonds = []
    for bond in base_input.extra_bonds:
        src = lookup((bond.src.chain_id, bond.src.res_idx))
        dst = lookup((bond.dst.chain_id, bond.dst.res_idx))
        if src is None or dst is None:
            continue
        try:
            bonds.append(InputInterBond.between(
                src, bond.src.atom_id, dst, bond.dst.atom_id, bond.bond_class, bond.bond_order
            ))
        except KeyError:
            continue
    return StructureInput(ligands=ligands, polymers=chains, inter_bonds=bonds, pdb_id=pdb_id)


def _all_coords_nan(mol: Chem.Mol) -> bool:
    """True when every coordinate of the Mol's conformer is NaN."""
    return bool(torch.isnan(torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float)).all())


def drop_unresolved_residues(structure: StructureInput) -> StructureInput:
    """Remove residues whose coordinates are all NaN."""
    structure.polymers = [
        [res for res in residues if not (res is None or res.mol is None or _all_coords_nan(res.mol))]
        for residues in structure.polymers
    ]
    return structure


def _polymer_coords(structure: StructureInput):
    """Resolved residue atom coordinates (float32) and their (chain, residue, atom) indices."""
    coords_list, indices = [], []
    for chain_idx, residues in enumerate(structure.polymers):
        for res_idx, res in enumerate(residues):
            coords = np.array(res.mol.GetConformer().GetPositions(), dtype=np.float32)
            unresolved = np.zeros(coords.shape[0], dtype=np.bool_)
            unresolved[res.unresolved_atom_idxs] = True
            valid = ~unresolved
            if valid.any():
                coords_list.append(coords[valid])
                indices.extend((chain_idx, res_idx, int(a)) for a in np.arange(coords.shape[0])[valid])
    coords = np.vstack(coords_list) if coords_list else np.empty((0, 3), dtype=np.float32)
    return coords, indices


def _ligand_coords(structure: StructureInput, target_ligand_idx: int):
    """Target ligand, a k-d tree of its resolved atoms, and resolved atoms of fully resolved other ligands."""
    if not structure.ligands:
        raise ValueError("No ligands found")
    candidates, others = [], []
    for ligand_idx, ligand in enumerate(structure.ligands):
        coords = np.array(ligand.mol.GetConformer().GetPositions(), dtype=np.float32)
        unresolved = np.zeros(coords.shape[0], dtype=np.bool_)
        unresolved[ligand.unresolved_atom_idxs] = True
        valid = ~unresolved
        if valid.any():
            if coords.shape[0] > 1:
                candidates.append((ligand, coords[valid], ligand_idx))
            if not unresolved.any():
                others.append((coords[valid], ligand_idx, np.arange(coords.shape[0])[valid]))
    if not candidates:
        raise ValueError("No multi-atom ligand with resolved coordinates")
    matched = [c for c in candidates if c[2] == target_ligand_idx]
    if not matched:
        raise ValueError(
            f"target ligand {target_ligand_idx} is not a multi-atom ligand with resolved coordinates; "
            f"valid candidates: {[c[2] for c in candidates]}"
        )
    target, target_coords, target_idx = matched[0]
    other_coords, other_index = [], []
    for coords, lig_idx, atom_idxs in others:
        if lig_idx != target_idx:
            other_coords.append(coords)
            other_index.extend((0, lig_idx, idx.item()) for idx in atom_idxs)
    other_coords = np.vstack(other_coords) if other_coords else np.empty((0, 3), dtype=np.float32)
    return target, cKDTree(target_coords), other_coords, other_index


def _nearest_pairs(coords, index, target_tree, target_atom_indices, threshold):
    """Per molecule, its closest atom pair to the target within threshold: (distance, target atom, *index)."""
    found: dict = {}
    dist, tree_idx = target_tree.query(coords, k=1, distance_upper_bound=threshold)
    keep = np.where(np.isfinite(dist))[0]
    for t_idx, d, p_idx in zip(tree_idx[keep], dist[keep], keep):
        target_atom = int(target_atom_indices[int(t_idx)])
        pid = index[p_idx]
        key = (pid[0], pid[1])
        if key not in found or d < found[key][0]:
            found[key] = (float(d), target_atom, *pid)
    return found


def select_context(
    structure: StructureInput,
    target_ligand_idx: int,
    threshold_dist: float = 7.0,
    max_context: int | None = 48,
):
    """Pick the residues and ligands within threshold_dist of the target and number them.

    Keeps the max_context closest ones (residues before ligands at equal
    distance). Returns the target, residues, ligands, nearest-atom edges and
    backbone bonds between consecutive selected residues.
    """
    target, target_tree, other_coords, other_index = _ligand_coords(structure, target_ligand_idx)
    target_atom_indices = np.delete(np.arange(target.mol.GetNumAtoms()), target.unresolved_atom_idxs)
    polymer_coords, polymer_index = _polymer_coords(structure)
    if other_coords.size == 0 and polymer_coords.size == 0:
        raise ValueError(
            f"Only single molecule found. PDB ID: {structure.pdb_id}, "
            f"Chosen Residue: {Chem.MolToCXSmiles(target.mol)}"
        )
    residue_pairs = (
        _nearest_pairs(polymer_coords, polymer_index, target_tree, target_atom_indices, threshold_dist)
        if polymer_coords.size > 0 else {}
    )
    ligand_pairs = (
        _nearest_pairs(other_coords, other_index, target_tree, target_atom_indices, threshold_dist)
        if other_coords.size > 0 else {}
    )
    if max_context is not None:
        merged = [("res", k, v) for k, v in residue_pairs.items()] + [("lig", k, v) for k, v in ligand_pairs.items()]
        merged.sort(key=lambda item: item[2][0])
        merged = merged[:max_context]
        residue_pairs = {k: v for kind, k, v in merged if kind == "res"}
        ligand_pairs = {k: v for kind, k, v in merged if kind == "lig"}

    target.complex_member_idx = 0
    residues, ligands, edges = [], [], []
    chain_groups: defaultdict[int, list[int]] = defaultdict(list)
    for i, (_, target_atom, chain_idx, res_idx, atom_idx) in enumerate(residue_pairs.values()):
        residues.append(structure.polymers[chain_idx][res_idx])
        residues[-1].complex_member_idx = i + 1
        edges.append(((0, target_atom), (i + 1, atom_idx)))
        chain_groups[chain_idx].append(res_idx)

    backbone_bonds = []
    for chain_idx, res_list in chain_groups.items():
        ordered = sorted(res_list)
        for i in range(1, len(ordered)):
            if ordered[i] == ordered[i - 1] + 1:
                src = structure.polymers[chain_idx][ordered[i - 1]]
                dst = structure.polymers[chain_idx][ordered[i]]
                consts = chain_type_to_constants[src.mol_type]
                bond = InputInterBond.between(
                    src, consts.bb_src_atom, dst, consts.bb_dst_atom, BondClass.covalent, BondOrder.single
                )
                if bond.bond_length <= MAX_BACKBONE_BOND_LENGTH:
                    backbone_bonds.append(bond)

    for i, (_, target_atom, _, ligand_id, atom_idx) in enumerate(ligand_pairs.values()):
        ligands.append(structure.ligands[ligand_id])
        member_idx = i + 1 + len(residues)
        ligands[-1].complex_member_idx = member_idx
        edges.append(((0, target_atom), (member_idx, atom_idx)))
    return target, residues, ligands, edges, backbone_bonds


def build_complex(
    structure: StructureInput,
    target_ligand_idx: int,
    builder_3d: MolToHierGraph,
    threshold_dist: float = 7.0,
    max_context: int | None = 48,
) -> ComplexMembers:
    """Select context around one ligand of a structure and attach inter-molecular bond features."""
    structure = drop_unresolved_residues(structure)
    target, residues, ligands, edges, backbone_bonds = select_context(
        structure, target_ligand_idx, threshold_dist, max_context
    )
    bonds = []
    for bond in structure.inter_bonds + backbone_bonds:
        if bond.src.complex_member_idx < 0 or bond.dst.complex_member_idx < 0:
            continue
        length = bond.bond_length if not isnan(bond.bond_length) else 0.0
        feature = single_bond_attr(
            builder_3d,
            bond.bond_order.to_rdkit_bond_type(),
            bond.bond_order == BondOrder.aromatic,
            length,
            None,
        )
        bonds.append((
            (bond.src.complex_member_idx, bond.src.atom_id_to_atom_idx[bond.src_atom_id]),
            (bond.dst.complex_member_idx, bond.dst.atom_id_to_atom_idx[bond.dst_atom_id]),
            feature,
        ))
    return ComplexMembers(
        members=[target, *residues, *ligands],
        inter_bonds=bonds,
        inter_graph_edges=edges,
        num_polymer_residues=len(residues),
        pdb_id=structure.pdb_id,
    )


def filled_mol(member: Member) -> Chem.Mol:
    """Copy of the member's Mol with unresolved atoms placed at the float32 centroid of resolved atoms.

    Raises ValueError if the NaN atoms differ from unresolved_atom_idxs or no atom is resolved.
    """
    mol = Chem.Mol(member.mol)
    conformer = mol.GetConformer()
    coords = torch.tensor(conformer.GetPositions(), dtype=torch.float, device="cpu")
    nan_rows = coords.isnan().any(dim=1)
    nan_atoms = nan_rows.nonzero(as_tuple=True)[0].tolist()
    if set(nan_atoms) != set(member.unresolved_atom_idxs):
        raise ValueError(f"NaN coordinates do not match the unresolved atoms: {Chem.MolToCXSmiles(member.mol)}")
    resolved = coords[~nan_rows]
    if resolved.numel() == 0:
        raise ValueError("Cannot fill coordinates for an all-unresolved molecule")
    center = resolved.mean(dim=0).tolist()
    for i in nan_atoms:
        conformer.SetAtomPosition(i, center)
    return mol
