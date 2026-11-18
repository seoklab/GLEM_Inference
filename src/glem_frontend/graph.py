from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import BondType
from torch import Tensor

from .featurizers.base import (
    AbstractAtomFeaturizer,
    AbstractBondFeaturizer,
    AbstractFragFeaturizer,
    AbstractMolFeaturizer,
    initialize_feature,
)


def bond_path_cost(mol: Chem.Mol) -> Tensor:

    def bond2cost(bond: Chem.Bond) -> int:
        bt = bond.GetBondType()
        costs = {
            BondType.SINGLE: 6,
            BondType.DOUBLE: 3,
            BondType.TRIPLE: 2,
            BondType.AROMATIC: 1,
        }
        return costs.get(bt, 12)

    graph = nx.Graph()
    graph.add_nodes_from(range(mol.GetNumAtoms()))
    graph.add_edges_from(
        [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), {"w": bond2cost(b)})
            for b in mol.GetBonds()
        ]
    )

    costs = np.full((len(graph), len(graph)), 2**10, dtype=np.int32)
    d: dict[int, int]
    for i, d in nx.all_pairs_dijkstra_path_length(graph, weight="w"):
        costs[i, list(d.keys())] = list(d.values())

    return torch.from_numpy(costs)


def _frag_path_cost(frag_num_atoms: list[int]) -> Tensor:
    num_frag = len(frag_num_atoms)
    frag_num_atoms_arr = np.array(frag_num_atoms)
    w_matrix = frag_num_atoms_arr[None, :] + frag_num_atoms_arr[:, None]

    graph = nx.Graph()
    graph.add_nodes_from(range(num_frag))
    graph.add_edges_from(
        [
            (i, j, {"w": w_matrix[i, j]})
            for i in range(num_frag)
            for j in range(num_frag)
        ]
    )

    costs = np.full((len(graph), len(graph)), 2**10, dtype=np.int32)
    d: dict[int, int]
    for i, d in nx.all_pairs_dijkstra_path_length(graph, weight="w"):
        costs[i, list(d.keys())] = list(d.values())

    return torch.from_numpy(costs)


@dataclass
class HierGraph:

    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    pos: Tensor
    pos_enc: Tensor | None = None

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]


@dataclass
class MolMetadata:

    num_atoms: int
    num_frags: int

    bond_idxs: list[tuple[int, int]]
    smiles: str
    frag_smiles: list[str]
    fragments: list[list[int]]
    map_atom2frag: Tensor
    fragment_labels: Tensor
    physicochem: Tensor

    atom_path_cost: Tensor
    frag_path_cost: Tensor


class MolToHierGraph:

    def __init__(
        self,
        atom_featurizer: AbstractAtomFeaturizer,
        bond_featurizer: AbstractBondFeaturizer,
        frag_featurizer: AbstractFragFeaturizer,
        mol_featurizer: AbstractMolFeaturizer,
    ):
        self.atom_featurizer = atom_featurizer
        self.bond_featurizer = bond_featurizer
        self.frag_featurizer = frag_featurizer
        self.mol_featurizer = mol_featurizer

        self.node_dim = sum(
            [
                self.atom_featurizer.num_features(),
                self.frag_featurizer.num_features(),
                1,
            ],
            3,
        )
        self.edge_dim = self.bond_featurizer.num_features() + 4

    def __call__(self, mol: Chem.Mol) -> tuple[HierGraph, MolMetadata]:
        atom_data = self.atom_featurizer.features(mol)
        atom_features = atom_data.scalar
        atom_position = atom_data.vector

        bond_data = self.bond_featurizer.features(mol)
        bond_idxs = bond_data.bond_idxs
        bond_features = bond_data.scalar

        frag_data = self.frag_featurizer.features(mol)
        frag_features = frag_data.scalar
        frag_position = frag_data.vector

        mol_data = self.mol_featurizer.features(mol)
        mol_feature = mol_data.scalar
        mol_position = mol_data.vector

        pos = torch.cat(
            [atom_position, frag_position, mol_position.unsqueeze_(0)]
        )

        atom_to_fragment: torch.Tensor = torch.tensor(
            [
                [atom, f]
                for f, frag in enumerate(
                    frag_data.fragments, start=len(atom_features)
                )
                for atom in frag
            ],
            dtype=torch.long,
        )

        mol_idx = len(atom_features) + len(frag_features)
        fragment_to_mol: torch.Tensor = torch.tensor(
            [[f, mol_idx] for f in range(len(atom_features), mol_idx)],
            dtype=torch.long,
        )
        atom_to_mol: torch.Tensor = torch.tensor(
            [[atom, mol_idx] for atom in range(len(atom_features))],
            dtype=torch.long,
        )

        x = initialize_feature(
            len(atom_features) + len(frag_features) + 1,
            self.node_dim,
        )
        atom_nfeat = atom_features.shape[1]
        x[: len(atom_features), :atom_nfeat] = atom_features
        x[: len(atom_features), -3] = 1

        frag_feat_begin = atom_nfeat
        frag_feat_end = frag_feat_begin + frag_features.shape[1]
        x[len(atom_features) : mol_idx, frag_feat_begin:frag_feat_end] = (
            frag_features
        )
        x[len(atom_features) : mol_idx, -2] = 1

        x[mol_idx, -1] = 1

        undir_edge_index = torch.cat(
            [bond_idxs, atom_to_fragment, atom_to_mol, fragment_to_mol]
        )
        undir_edge_index = undir_edge_index.T.contiguous()

        edge_attr = initialize_feature(
            undir_edge_index.shape[1], self.edge_dim
        )
        edge_attr[: len(bond_idxs), : bond_features.shape[1]] = bond_features
        edge_attr[: len(bond_idxs), -4] = 1
        edge_attr[
            len(bond_idxs) : len(bond_idxs) + len(atom_to_fragment), -3
        ] = 1
        edge_attr[
            len(bond_idxs) + len(atom_to_fragment) : len(bond_idxs)
            + len(atom_to_fragment)
            + len(atom_to_mol),
            -2,
        ] = 1
        edge_attr[
            len(bond_idxs) + len(atom_to_fragment) + len(atom_to_mol) :, -1
        ] = 1

        edge_index = torch.zeros(
            2, undir_edge_index.shape[1] * 2, dtype=torch.int64
        )
        edge_index[:, ::2] = undir_edge_index
        edge_index[:, 1::2] = undir_edge_index.flip(0)
        edge_attr = edge_attr.repeat_interleave(2, dim=0)

        atom_path_cost = bond_path_cost(mol)
        frag_num_atoms = [len(frag) for frag in frag_data.fragments]
        frag_path_cost = _frag_path_cost(frag_num_atoms)

        metadata = MolMetadata(
            num_atoms=len(atom_features),
            num_frags=len(frag_data.fragments),
            bond_idxs=[(src.item(), dst.item()) for src, dst in bond_idxs],
            smiles=Chem.MolToSmiles(mol),
            frag_smiles=[
                Chem.MolFragmentToSmiles(mol, frag)
                for frag in frag_data.fragments
            ],
            fragments=[list(frag) for frag in frag_data.fragments],
            map_atom2frag=atom_to_fragment,
            fragment_labels=frag_data.fragment_labels,
            physicochem=mol_feature,
            atom_path_cost=atom_path_cost,
            frag_path_cost=frag_path_cost,
        )

        return (
            HierGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos),
            metadata,
        )
