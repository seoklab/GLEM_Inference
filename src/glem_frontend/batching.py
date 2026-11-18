"""Batching: per-molecule graphs and metadata -> the 36 flat network input tensors."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .contract import GRAPH_FIELDS, INPUT_NAMES
from .graph import HierGraph, MolMetadata


@dataclass
class MolBatchInfo:
    """What the front end knows about a batch besides the network inputs."""

    atom_counts: Tensor  # shape: (B,), heavy atoms per molecule
    frag_counts: Tensor  # shape: (B,), fragments per molecule
    smiles: list[str]  # canonical SMILES per molecule
    frag_smiles: list[list[str]]  # fragment SMILES per molecule
    fragments: list[list[list[int]]]  # atom indices of each fragment, per molecule

    @property
    def num_molecules(self) -> int:
        return len(self.smiles)

    def to(self, device: torch.device | str) -> "MolBatchInfo":
        self.atom_counts = self.atom_counts.to(device)
        self.frag_counts = self.frag_counts.to(device)
        return self


def collate_graphs(graphs: list[HierGraph]) -> "OrderedDict[str, Tensor]":
    """Concatenate graphs into one disjoint graph with a node-to-molecule vector.

    Edge indices are shifted by the number of nodes that come before each
    graph. Keys are GRAPH_FIELDS.
    """
    node_counts = [g.num_nodes for g in graphs]
    edge_index, offset = [], 0
    for g, n in zip(graphs, node_counts):
        edge_index.append(g.edge_index + offset)
        offset += n

    out: "OrderedDict[str, Tensor]" = OrderedDict()
    out["x"] = torch.cat([g.x for g in graphs], dim=0)
    out["edge_index"] = torch.cat(edge_index, dim=1)
    out["edge_attr"] = torch.cat([g.edge_attr for g in graphs], dim=0)
    out["pos"] = torch.cat([g.pos for g in graphs], dim=0)
    out["pos_enc"] = torch.cat([g.pos_enc for g in graphs], dim=0)
    out["batch"] = torch.arange(len(graphs)).repeat_interleave(
        torch.tensor(node_counts)
    )
    assert tuple(out) == GRAPH_FIELDS
    return out


def _pad_and_stack_cost_matrices(
    matrices: list[Tensor], padded_L: int
) -> Tensor:
    """Zero-pad square matrices to (padded_L, padded_L) and stack them."""
    padded = []
    for mtx in matrices:
        pad_size = padded_L - mtx.shape[0]
        padded_mtx = F.pad(mtx, (0, pad_size, 0, pad_size), "constant", 0)
        padded.append(padded_mtx)
    return torch.stack(padded)


def _precompute_frag_label_indices(
    batch_metadata: list[MolMetadata],
) -> tuple[Tensor, Tensor]:
    """Batch-wide node numbers of the fragment nodes, and their labels."""
    indices = []
    labels = []
    offset = 0
    for md in batch_metadata:
        start = offset + md.num_atoms
        end = start + md.num_frags
        indices.append(torch.arange(start, end))
        labels.append(md.fragment_labels)
        offset = end + 1  # +1 for mol node

    return torch.cat(indices), torch.cat(labels)


def _precompute_atom_edge_linear_idx(
    batch_metadata: list[MolMetadata],
    max_atoms: int,
) -> Tensor:
    """Index of each directed bond edge in a flattened (B, max_atoms, max_atoms) tensor.

    The order matches the graph's bond edges: (u->v, v->u) per bond, molecule
    after molecule.
    """
    if max_atoms <= 0:
        return torch.empty((0,), dtype=torch.long)

    linear_indices: list[Tensor] = []
    for bi, md in enumerate(batch_metadata):
        if not md.bond_idxs:
            continue

        bond_idxs = torch.tensor(md.bond_idxs, dtype=torch.long)
        if bond_idxs.numel() == 0:
            continue

        edge_index = torch.zeros(2, bond_idxs.shape[0] * 2, dtype=torch.long)
        edge_index[:, ::2] = bond_idxs.T
        edge_index[:, 1::2] = bond_idxs.T.flip(0)

        rows = edge_index[0]
        cols = edge_index[1]
        linear = (bi * max_atoms + rows) * max_atoms + cols
        linear_indices.append(linear)

    if not linear_indices:
        return torch.empty((0,), dtype=torch.long)

    return torch.cat(linear_indices)


def _precompute_frag2atom_indices(
    batch_metadata: list[MolMetadata],
    max_frags: int,
) -> "OrderedDict[str, Tensor]":
    """Fragment membership of atoms, and atom pairs inside and across fragments.

    Group ids encode max_frags: molecule * max_frags + fragment for pairs
    inside a fragment, molecule * max_frags**2 + fi * max_frags + fj (fi < fj)
    for pairs across two fragments.
    """
    batch_indices_l, frag_indices_l, atom_indices_l = [], [], []

    frag_atom_counts = torch.zeros(
        (len(batch_metadata), max_frags, 1), dtype=torch.long
    )

    intra_b, intra_i, intra_j, intra_groups = [], [], [], []
    inter_b, inter_i, inter_j, inter_groups = [], [], [], []

    for bi, md in enumerate(batch_metadata):
        map_atom2frag = md.map_atom2frag
        if map_atom2frag.numel() == 0:
            continue

        atom_idx = map_atom2frag[:, 0]
        frag_idx = map_atom2frag[:, 1] - md.num_atoms
        batch_indices_l.append(torch.full_like(atom_idx, bi))
        frag_indices_l.append(frag_idx)
        atom_indices_l.append(atom_idx)

        if max_frags > 0:
            frag_counts = torch.bincount(frag_idx, minlength=max_frags).to(
                torch.long
            )
            frag_atom_counts[bi, :, 0] = frag_counts

        frag_atoms: list[list[int]] = [[] for _ in range(md.num_frags)]
        for atom_i, frag_i in zip(atom_idx.tolist(), frag_idx.tolist()):
            frag_atoms[frag_i].append(atom_i)

        frag_atom_tensors: list[tuple[int, Tensor]] = []
        for fi, atoms_list in enumerate(frag_atoms):
            if not atoms_list:
                continue
            atoms_t = torch.tensor(atoms_list, dtype=torch.int64)
            frag_atom_tensors.append((fi, atoms_t))

            n = len(atoms_list)
            if n > 1:
                idx_i = atoms_t.repeat(n)
                idx_j = atoms_t.repeat_interleave(n)
                mask = idx_i != idx_j
                num_pairs = int(mask.sum().item())
                intra_b.append(
                    torch.full(
                        (num_pairs,),
                        bi,
                        dtype=torch.int64,
                    )
                )
                intra_i.append(idx_i[mask])
                intra_j.append(idx_j[mask])
                intra_groups.append(
                    torch.full(
                        (num_pairs,),
                        bi * max_frags + fi,
                        dtype=torch.int64,
                    )
                )
            else:
                intra_b.append(
                    torch.tensor(
                        [bi],
                        dtype=torch.int64,
                    )
                )
                intra_i.append(atoms_t)
                intra_j.append(atoms_t)
                intra_groups.append(
                    torch.tensor(
                        [bi * max_frags + fi],
                        dtype=torch.int64,
                    )
                )

        nf = len(frag_atom_tensors)
        for g1 in range(nf):
            fi, atoms_fi = frag_atom_tensors[g1]
            n_fi = atoms_fi.numel()
            for g2 in range(g1 + 1, nf):
                fj, atoms_fj = frag_atom_tensors[g2]
                n_fj = atoms_fj.numel()
                idx_i = torch.cat(
                    [atoms_fi.repeat(n_fj), atoms_fj.repeat(n_fi)]
                )
                idx_j = torch.cat(
                    [
                        atoms_fj.repeat_interleave(n_fi),
                        atoms_fi.repeat_interleave(n_fj),
                    ]
                )
                group_id = bi * (max_frags * max_frags) + fi * max_frags + fj
                inter_b.append(
                    torch.full(
                        (idx_i.numel(),),
                        bi,
                        dtype=torch.int64,
                    )
                )
                inter_i.append(idx_i)
                inter_j.append(idx_j)
                inter_groups.append(
                    torch.full(
                        (idx_i.numel(),),
                        group_id,
                        dtype=torch.int64,
                    )
                )

    if batch_indices_l:
        batch_idx = torch.cat(batch_indices_l)
        frag_idx = torch.cat(frag_indices_l)
        atom_idx = torch.cat(atom_indices_l)
        batch_frag2atom = torch.stack([batch_idx, frag_idx, atom_idx])
        frag2atom_linear_idx = batch_idx * max_frags + frag_idx
    else:
        batch_frag2atom = torch.empty((3, 0), dtype=torch.int64)
        frag2atom_linear_idx = torch.empty((0,), dtype=torch.int64)

    if intra_b:
        intra_pair_indices = torch.stack(
            [torch.cat(intra_b), torch.cat(intra_i), torch.cat(intra_j)]
        )
        intra_group_ids = torch.cat(intra_groups)
    else:
        intra_pair_indices = torch.empty((3, 0), dtype=torch.int64)
        intra_group_ids = torch.empty((0,), dtype=torch.int64)

    if inter_b:
        inter_pair_indices = torch.stack(
            [torch.cat(inter_b), torch.cat(inter_i), torch.cat(inter_j)]
        )
        inter_group_ids = torch.cat(inter_groups)
    else:
        inter_pair_indices = torch.empty((3, 0), dtype=torch.int64)
        inter_group_ids = torch.empty((0,), dtype=torch.int64)

    if intra_group_ids.numel() > 0 and max_frags > 0:
        intra_unique_groups = torch.unique(intra_group_ids)
        intra_group_batch_idx = intra_unique_groups // max_frags
        intra_group_frag_idx = intra_unique_groups % max_frags
    else:
        intra_unique_groups = torch.empty((0,), dtype=torch.int64)
        intra_group_batch_idx = torch.empty((0,), dtype=torch.int64)
        intra_group_frag_idx = torch.empty((0,), dtype=torch.int64)

    if inter_group_ids.numel() > 0 and max_frags > 0:
        inter_unique_groups = torch.unique(inter_group_ids)
        frag_pair_size = max_frags * max_frags
        inter_group_batch_idx = inter_unique_groups // frag_pair_size
        remainder = inter_unique_groups % frag_pair_size
        inter_group_fi = remainder // max_frags
        inter_group_fj = remainder % max_frags
    else:
        inter_unique_groups = torch.empty((0,), dtype=torch.int64)
        inter_group_batch_idx = torch.empty((0,), dtype=torch.int64)
        inter_group_fi = torch.empty((0,), dtype=torch.int64)
        inter_group_fj = torch.empty((0,), dtype=torch.int64)

    return OrderedDict(
        batch_frag2atom=batch_frag2atom,
        frag2atom_linear_idx=frag2atom_linear_idx,
        frag_atom_counts=frag_atom_counts,
        intra_pair_indices=intra_pair_indices,
        intra_group_ids=intra_group_ids,
        intra_unique_groups=intra_unique_groups,
        intra_group_batch_idx=intra_group_batch_idx,
        intra_group_frag_idx=intra_group_frag_idx,
        inter_pair_indices=inter_pair_indices,
        inter_group_ids=inter_group_ids,
        inter_unique_groups=inter_unique_groups,
        inter_group_batch_idx=inter_group_batch_idx,
        inter_group_fi=inter_group_fi,
        inter_group_fj=inter_group_fj,
    )


def build_flat_inputs(
    graphs_2d: list[HierGraph],
    graphs_3d: list[HierGraph],
    batch_2D_metadata: list[MolMetadata],
    batch_3D_metadata: list[MolMetadata],
) -> tuple["OrderedDict[str, Tensor]", MolBatchInfo]:
    """Batch per-molecule graphs and metadata into the 36 flat input tensors.

    Returns CPU tensors keyed by INPUT_NAMES in contract order, plus a
    MolBatchInfo. Several index tensors encode the padded sizes of this batch,
    so flat inputs of two batches cannot be concatenated.
    """
    if not batch_2D_metadata:
        raise ValueError("Cannot build network inputs from zero molecules.")

    flat: "OrderedDict[str, Tensor]" = OrderedDict()
    for prefix, graphs in (("g2d", graphs_2d), ("g3d", graphs_3d)):
        for field, tensor in collate_graphs(graphs).items():
            flat[f"{prefix}_{field}"] = tensor

    flat["physichem"] = torch.stack(
        [md.physicochem for md in batch_3D_metadata]
    )

    frag_label_indices, frag_labels_concat = _precompute_frag_label_indices(
        batch_2D_metadata
    )
    flat["frag_label_idxs"] = frag_label_indices
    flat["frag_labels"] = frag_labels_concat

    max_atoms = max(md.num_atoms for md in batch_2D_metadata)
    max_frags = max(md.num_frags for md in batch_2D_metadata)

    # Node numbers of atom and fragment nodes in the batched graph.
    num_atoms_list = [md.num_atoms for md in batch_3D_metadata]
    num_frags_list = [md.num_frags for md in batch_3D_metadata]
    hier_atom_idx, hier_frag_idx = [], []
    cum_nodes = 0
    for na, nf in zip(num_atoms_list, num_frags_list):
        hier_atom_idx.append(torch.arange(na) + cum_nodes)
        hier_frag_idx.append(torch.arange(nf) + na + cum_nodes)
        cum_nodes += na + nf + 1
    hier_num_frags = torch.tensor(num_frags_list)
    flat["hier_atom_node_idx"] = torch.cat(hier_atom_idx)
    flat["hier_frag_node_idx"] = torch.cat(hier_frag_idx)
    flat["hier_cum_frags_mol"] = torch.cat(
        [torch.tensor([0]), torch.cumsum(hier_num_frags + 1, dim=0)]
    )

    flat["atom2d_edge_linear_idx"] = _precompute_atom_edge_linear_idx(
        batch_2D_metadata, max_atoms
    )
    flat["atom3d_edge_linear_idx"] = _precompute_atom_edge_linear_idx(
        batch_3D_metadata, max_atoms
    )
    flat["atom_path_cost_mtx"] = _pad_and_stack_cost_matrices(
        [md.atom_path_cost for md in batch_2D_metadata], max_atoms
    )
    flat["frag_path_cost_mtx"] = _pad_and_stack_cost_matrices(
        [md.frag_path_cost for md in batch_2D_metadata], max_frags
    )

    flat.update(_precompute_frag2atom_indices(batch_3D_metadata, max_frags))
    assert tuple(flat) == INPUT_NAMES

    info = MolBatchInfo(
        atom_counts=torch.tensor(num_atoms_list, dtype=torch.long),
        frag_counts=torch.tensor(num_frags_list, dtype=torch.long),
        smiles=[md.smiles for md in batch_3D_metadata],
        frag_smiles=[list(md.frag_smiles) for md in batch_3D_metadata],
        fragments=[md.fragments for md in batch_3D_metadata],
    )
    return flat, info
