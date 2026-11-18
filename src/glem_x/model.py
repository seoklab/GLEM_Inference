"""GLEM-X forward glue: two GLEM-L calls, the complex graph, the head call and the output views.

Complexes are featurized per member with glem_frontend. One GLEM-L call
embeds every context member of the batch and one embeds every target; their
outputs become node and bond features of one graph per complex, which the
head network refines. Only indexing and copying happens here.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import Tensor

from glem_frontend import LigandEmbedding, PreparedMolecule, build_flat_inputs, run_network
from glem_frontend.graph import HierGraph

NODE_DIM = 512
EDGE_DIM = 256
COV_DIM = 15
HEAD_INPUT_NAMES = ("x", "pos", "edge_index", "edge_attr", "batch", "cov_feat", "cov_ptr", "cov_rows")
HEAD_OUTPUT_NAMES = ("node_emb", "edge_emb", "node_coord")
VIEWS = ("mol", "atom", "frag", "hierarchical", "raw")


@dataclass
class PreparedComplex:
    """Featurized members of one complex (target first) and its inter-molecular links.

    inter_bonds holds ((member, atom), (member, atom), 15-value feature);
    inter_graph_edges holds ((0, target atom), (member, atom)) nearest-atom links.
    """

    molecules: list[PreparedMolecule]
    unresolved_atom_idxs: list[list[int]]
    smiles: list[str]
    inter_bonds: list = field(default_factory=list)
    inter_graph_edges: list = field(default_factory=list)
    num_polymer_residues: int = 0
    pdb_id: str = ""

    @property
    def num_members(self) -> int:
        return len(self.molecules)


@dataclass
class HierTensor:
    """Node values as one tensor and split per complex and member: atom, frag and mol [C, M, n, D]."""

    node: Tensor
    atom: Tensor
    frag: Tensor
    mol: Tensor


@dataclass
class GlemXRawOutput:
    """All GLEM-X outputs of one batch.

    complex_graph is the head input; its covalent-bond rows of edge_attr are
    zero because the head file fills them. glem_l_calls holds, per GLEM-L
    call, its role, descriptor input, hidden fragment nodes and nine outputs.
    """

    node_emb: HierTensor
    node_coord: HierTensor
    ref_coord: HierTensor
    edge_emb: Tensor
    intra_mol_edge_idx: Tensor
    intra_mol_edge_attr: Tensor
    complex_graph: dict
    g2t_map: Tensor
    complex_len: list[int]
    target_idx: list[int]
    num_atoms: Tensor
    num_frags: Tensor
    smiles: list[str]
    glem_l_calls: list[dict]


def _clone_graph(graph: HierGraph) -> HierGraph:
    """Deep copy of a molecule graph."""
    return HierGraph(
        x=graph.x.clone(),
        edge_index=graph.edge_index.clone(),
        edge_attr=graph.edge_attr.clone(),
        pos=graph.pos.clone(),
        pos_enc=None if graph.pos_enc is None else graph.pos_enc.clone(),
    )


def hide_unresolved_atoms(graph_2d: HierGraph, graph_3d: HierGraph, molecule: PreparedMolecule, unresolved: list[int]) -> Tensor:
    """Zero unresolved atoms and the fragments that contain them, in place; returns those fragment nodes.

    Hidden nodes and the molecule node move to the centroid of the resolved
    atoms, and 3-D bond features touching an unresolved atom are zeroed.
    """
    md = molecule.metadata_3d
    unres = graph_3d.edge_index.new_tensor(unresolved)
    if unres.numel() == 0:
        return unres
    a2f = md.map_atom2frag
    frag = a2f[torch.isin(a2f[:, 0], unres), 1].unique()
    resolved = torch.ones(md.num_atoms, dtype=torch.bool)
    resolved[unres] = False
    center = graph_3d.pos[: md.num_atoms][resolved].mean(dim=0)
    hidden = torch.cat([unres, frag])
    graph_2d.x[hidden] = 0
    graph_3d.x[hidden] = 0
    graph_3d.pos[hidden] = center
    graph_3d.pos[-1] = center
    num_bond_edges = 2 * len(md.bond_idxs)
    bonds = graph_3d.edge_index[:, :num_bond_edges]
    graph_3d.edge_attr[:num_bond_edges][torch.isin(bonds, unres).any(0)] = 0
    return frag


def glem_l_inputs(
    molecules: Sequence[PreparedMolecule],
    graphs_2d: Sequence[HierGraph],
    graphs_3d: Sequence[HierGraph],
    hidden_frag: Sequence[Tensor],
    zero_physichem: Sequence[bool],
) -> "OrderedDict[str, Tensor]":
    """Flat GLEM-L inputs of one call, with chosen descriptor rows zeroed and hidden fragments labelled 0."""
    metadata = [m.metadata_3d for m in molecules]
    flat, _ = build_flat_inputs(list(graphs_2d), list(graphs_3d), metadata, metadata)
    rows = torch.tensor(list(zero_physichem), dtype=torch.bool)
    flat["physichem"][rows] = 0
    hidden_nodes = global_hidden_frag(graphs_2d, hidden_frag)
    if hidden_nodes.numel():
        flat["frag_labels"][torch.isin(flat["frag_label_idxs"], hidden_nodes)] = 0
    return flat


def global_hidden_frag(graphs: Sequence[HierGraph], hidden_frag: Sequence[Tensor]) -> Tensor:
    """Hidden fragment nodes renumbered from per-molecule to batch-wide node indices."""
    parts, offset = [], 0
    for graph, frag in zip(graphs, hidden_frag):
        parts.append(frag + offset)
        offset += graph.num_nodes
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long)


def graph_to_tensor_map(complex_len: list[int], num_atoms: list[int], num_frags: list[int]) -> Tensor:
    """Per node of the batched complex graph: [node type 0/1/2, complex, member, local index]."""
    rows = []
    mol = 0
    for c, length in enumerate(complex_len):
        for m in range(length):
            na, nf = num_atoms[mol], num_frags[mol]
            rows += [(0, c, m, i) for i in range(na)]
            rows += [(1, c, m, i) for i in range(nf)]
            rows.append((2, c, m, 0))
            mol += 1
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 4)


def _per_member(node_t: Tensor, g2t: Tensor, node_type: int, num_complexes: int, max_members: int) -> Tensor:
    """Scatter the nodes of one type into a zero-padded [C, M, n, D] tensor."""
    sel = (g2t[:, 0] == node_type).nonzero(as_tuple=True)[0]
    feat = node_t.shape[-1]
    if sel.numel() == 0:
        return node_t.new_zeros((num_complexes, max_members, 0, feat))
    mapping = g2t[sel]
    out = node_t.new_zeros((num_complexes, max_members, int(mapping[:, 3].max()) + 1, feat))
    out[mapping[:, 1], mapping[:, 2], mapping[:, 3]] = node_t[sel]
    return out


def split_hier(node_t: Tensor, g2t: Tensor, num_complexes: int, max_members: int) -> HierTensor:
    """Node tensor split into per-member atom, fragment and molecule tensors."""
    return HierTensor(
        node=node_t,
        atom=_per_member(node_t, g2t, 0, num_complexes, max_members),
        frag=_per_member(node_t, g2t, 1, num_complexes, max_members),
        mol=_per_member(node_t, g2t, 2, num_complexes, max_members),
    )


def select_view(raw: GlemXRawOutput, return_as: str = "mol") -> LigandEmbedding | GlemXRawOutput:
    """Target-ligand view of a raw output: "mol", "atom", "frag", "hierarchical" or "raw".

    Atom and fragment axes are padded to the largest member of the batch,
    context included; atom_mask and frag_mask mark the target's own entries.
    """
    if return_as == "raw":
        return raw
    if return_as not in VIEWS:
        raise ValueError(f"Unknown return_as={return_as!r}. Choose from {', '.join(map(repr, VIEWS))}.")
    mol_emb = raw.node_emb.mol[:, 0, 0, :]
    if return_as == "mol":
        return LigandEmbedding(mol=mol_emb)
    num_atoms = raw.num_atoms[raw.target_idx]
    num_frags = raw.num_frags[raw.target_idx]
    atom_emb = raw.node_emb.atom[:, 0, :, :]
    atom_mask = torch.arange(atom_emb.shape[1], device=atom_emb.device).unsqueeze(0) < num_atoms.unsqueeze(1).to(atom_emb.device)
    if return_as == "atom":
        return LigandEmbedding(mol=mol_emb, atom=atom_emb, atom_mask=atom_mask)
    frag_emb = raw.node_emb.frag[:, 0, :, :]
    frag_mask = torch.arange(frag_emb.shape[1], device=frag_emb.device).unsqueeze(0) < num_frags.unsqueeze(1).to(frag_emb.device)
    if return_as == "frag":
        return LigandEmbedding(mol=mol_emb, frag=frag_emb, frag_mask=frag_mask)
    return LigandEmbedding(
        mol=mol_emb,
        atom=atom_emb,
        frag=frag_emb,
        atom_mask=atom_mask,
        frag_mask=frag_mask,
        coord=raw.node_coord.atom[:, 0, :, :],
    )


def forward_complexes(complexes: Sequence[PreparedComplex], glem_l, head, device: torch.device) -> GlemXRawOutput:
    """Run GLEM-X on a batch of prepared complexes and return every output.

    glem_l takes the 36 flat GLEM-L inputs; head takes HEAD_INPUT_NAMES and
    returns HEAD_OUTPUT_NAMES. Glue runs on CPU; outputs stay on device.
    """
    if not complexes:
        raise ValueError("Cannot embed zero complexes.")
    molecules = [m for c in complexes for m in c.molecules]
    unresolved = [u for c in complexes for u in c.unresolved_atom_idxs]
    complex_len = [c.num_members for c in complexes]
    target_idx = [sum(complex_len[:i]) for i in range(len(complexes))]
    num_atoms = [m.metadata_3d.num_atoms for m in molecules]
    num_frags = [m.metadata_3d.num_frags for m in molecules]
    is_target = [i in target_idx for i in range(len(molecules))]

    graphs_2d = [_clone_graph(m.graph_2d) for m in molecules]
    graphs_3d = [_clone_graph(m.graph_3d) for m in molecules]
    hidden_frag = [hide_unresolved_atoms(g2, g3, m, u) for g2, g3, m, u in zip(graphs_2d, graphs_3d, molecules, unresolved)]

    offsets = []
    for start, length in zip(target_idx, complex_len):
        cog = graphs_3d[start].pos[: num_atoms[start]].mean(dim=0)
        for graph in graphs_3d[start : start + length]:
            graph.pos = graph.pos - cog
            offsets.extend([cog] * graph.pos.shape[0])
    offsets = torch.stack(offsets)

    rows: dict[int, tuple[int, OrderedDict]] = {}
    calls = []
    for role in ("context", "target"):
        idx = [i for i in range(len(molecules)) if is_target[i] == (role == "target")]
        if not idx:
            continue
        zero = [True if role == "target" else bool(unresolved[i]) for i in idx]
        flat = glem_l_inputs(
            [molecules[i] for i in idx],
            [graphs_2d[i] for i in idx],
            [graphs_3d[i] for i in idx],
            [hidden_frag[i] for i in idx],
            zero,
        )
        out = run_network(glem_l, flat, device)
        cpu_out = OrderedDict((k, v.cpu()) for k, v in out.items())
        calls.append({
            "role": role,
            "physichem": flat["physichem"],
            "hidden_frag": global_hidden_frag([graphs_2d[i] for i in idx], [hidden_frag[i] for i in idx]),
            "outputs": out,
        })
        for r, i in enumerate(idx):
            rows[i] = (r, cpu_out)

    xs, poss, edge_index, edge_attr, batch, cov_feat, cov_rows, cov_ptr = [], [], [], [], [], [], [], [0]
    node_off = edge_off = 0
    mol = 0
    for c, comp in enumerate(complexes):
        mol_off = []
        comp_nodes = 0
        comp_edges = 0
        for m in range(comp.num_members):
            i = mol + m
            r, out = rows[i]
            g3 = graphs_3d[i]
            na, nf, n_nodes = num_atoms[i], num_frags[i], g3.num_nodes
            x = torch.zeros((n_nodes, NODE_DIM), dtype=torch.float32)
            x[:na] = out["emb_atom_single"][r][:na]
            x[na : na + nf] = out["emb_frag_single"][r][:nf]
            x[na + nf] = 0
            ea = torch.zeros((g3.edge_index.shape[1], EDGE_DIM), dtype=torch.float32)
            nb2 = 2 * len(molecules[i].metadata_3d.bond_idxs)
            bond_ei = g3.edge_index[:, :nb2]
            ea[:nb2] = out["emb_atom_pair"][r][bond_ei[0], bond_ei[1]]
            xs.append(x)
            poss.append(g3.pos)
            edge_index.append(g3.edge_index + node_off + comp_nodes)
            edge_attr.append(ea)
            mol_off.append(comp_nodes)
            comp_nodes += n_nodes
            comp_edges += g3.edge_index.shape[1]
        for links, is_cov in ((comp.inter_bonds, True), (comp.inter_graph_edges, False)):
            if not links:
                continue
            pairs = torch.tensor(
                [[node_off + mol_off[s[0]] + s[1], node_off + mol_off[d[0]] + d[1]] for s, d, *_ in links],
                dtype=torch.long,
            ).T
            both = torch.zeros((2, 2 * pairs.shape[1]), dtype=torch.long)
            both[:, ::2] = pairs
            both[:, 1::2] = pairs.flip(0)
            if is_cov:
                cov_rows.append(torch.arange(edge_off + comp_edges, edge_off + comp_edges + both.shape[1]))
                cov_feat.extend(feature.to(torch.float32) for _, _, feature in links)
            edge_index.append(both)
            edge_attr.append(torch.zeros((both.shape[1], EDGE_DIM), dtype=torch.float32))
            comp_edges += both.shape[1]
        cov_ptr.append(cov_ptr[-1] + len(comp.inter_bonds))
        batch.append(torch.full((comp_nodes,), c, dtype=torch.long))
        node_off += comp_nodes
        edge_off += comp_edges
        mol += comp.num_members

    head_in = OrderedDict(
        x=torch.cat(xs),
        pos=torch.cat(poss),
        edge_index=torch.cat(edge_index, dim=1),
        edge_attr=torch.cat(edge_attr),
        batch=torch.cat(batch),
        cov_feat=torch.stack(cov_feat) if cov_feat else torch.zeros((0, COV_DIM), dtype=torch.float32),
        cov_ptr=torch.tensor(cov_ptr, dtype=torch.long),
        cov_rows=torch.cat(cov_rows) if cov_rows else torch.zeros(0, dtype=torch.long),
    )
    node_emb, edge_emb, node_coord = head(*[head_in[k].to(device) for k in HEAD_INPUT_NAMES])

    offsets = offsets.to(device)
    node_coord = node_coord + offsets
    ref_pos = head_in["pos"].to(device) + offsets
    g2t = graph_to_tensor_map(complex_len, num_atoms, num_frags).to(device)
    ei = head_in["edge_index"].to(device)
    paired = torch.stack([g2t[ei[0]], g2t[ei[1]]], dim=1)
    intra = (paired[:, 0, 1:3] == paired[:, 1, 1:3]).all(dim=-1)
    max_members = max(complex_len)
    num_c = len(complexes)
    graph = {k: head_in[k] for k in ("x", "edge_index", "edge_attr", "pos", "batch")}
    graph["ptr"] = torch.tensor([0] + [int(v) for v in torch.cumsum(torch.tensor(
        [sum(m.graph_3d.num_nodes for m in c.molecules) for c in complexes]), 0)], dtype=torch.long)
    graph["cov_feat"], graph["cov_ptr"], graph["cov_rows"] = head_in["cov_feat"], head_in["cov_ptr"], head_in["cov_rows"]
    return GlemXRawOutput(
        node_emb=split_hier(node_emb, g2t, num_c, max_members),
        node_coord=split_hier(node_coord, g2t, num_c, max_members),
        ref_coord=split_hier(ref_pos, g2t, num_c, max_members),
        edge_emb=edge_emb,
        intra_mol_edge_idx=paired[intra],
        intra_mol_edge_attr=edge_emb[intra],
        complex_graph=graph,
        g2t_map=g2t,
        complex_len=complex_len,
        target_idx=target_idx,
        num_atoms=torch.tensor(num_atoms, dtype=torch.int32),
        num_frags=torch.tensor(num_frags, dtype=torch.int32),
        smiles=[s for c in complexes for s in c.smiles],
        glem_l_calls=calls,
    )


def merge_views(parts: Sequence[LigandEmbedding]) -> LigandEmbedding:
    """Concatenate views of consecutive batches, zero-padding atom and fragment axes."""
    def cat(name):
        tensors = [getattr(p, name) for p in parts]
        if tensors[0] is None:
            return None
        size = max(t.shape[1] for t in tensors)
        padded = []
        for t in tensors:
            out = t.new_zeros((t.shape[0], size, *t.shape[2:]))
            out[:, : t.shape[1]] = t
            padded.append(out)
        return torch.cat(padded)

    return LigandEmbedding(
        mol=torch.cat([p.mol for p in parts]),
        atom=cat("atom"),
        frag=cat("frag"),
        atom_mask=cat("atom_mask"),
        frag_mask=cat("frag_mask"),
        coord=cat("coord"),
    )
