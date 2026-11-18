"""Names, dtypes and shapes of the flat tensors exchanged with the GLEM-L network.

The network takes 36 input tensors and returns 9 output tensors. This module
holds their order and layout and a checker; it contains no network code.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Mapping

from torch import Tensor

# Per-graph tensors, in the order they appear in the flat inputs.
GRAPH_FIELDS = ("x", "edge_index", "edge_attr", "pos", "pos_enc", "batch")

# Index tensors that follow the two graphs and the descriptor tensor.
META_TENSOR_FIELDS = (
    "frag_label_idxs",
    "frag_labels",
    "hier_atom_node_idx",
    "hier_frag_node_idx",
    "hier_cum_frags_mol",
    "atom2d_edge_linear_idx",
    "atom3d_edge_linear_idx",
    "atom_path_cost_mtx",
    "frag_path_cost_mtx",
    "batch_frag2atom",
    "frag2atom_linear_idx",
    "frag_atom_counts",
    "intra_pair_indices",
    "intra_group_ids",
    "intra_unique_groups",
    "intra_group_batch_idx",
    "intra_group_frag_idx",
    "inter_pair_indices",
    "inter_group_ids",
    "inter_unique_groups",
    "inter_group_batch_idx",
    "inter_group_fi",
    "inter_group_fj",
)

# Dimension symbols used in INPUT_SPEC and OUTPUT_SPEC. Integers are fixed feature sizes.
DIM_SYMBOLS = OrderedDict(
    [
        ("B", "number of molecules in the batch"),
        ("SA", "total number of heavy atoms in the batch"),
        ("SF", "total number of fragments in the batch"),
        ("N", "total number of graph nodes = SA + SF + B (atoms, fragments, one molecule node each)"),
        ("E", "total number of directed graph edges = 2 * sum over molecules of (bonds + atom-to-fragment links + atoms + fragments)"),
        ("A", "largest heavy-atom count of any molecule in the batch"),
        ("F", "largest fragment count of any molecule in the batch"),
        ("EB", "total number of directed bond edges = 2 * total number of bonds"),
        ("P", "number of (atom, fragment) membership pairs"),
        ("QI", "number of ordered atom pairs that share a fragment"),
        ("UI", "number of distinct fragments that own such pairs"),
        ("QX", "number of ordered atom pairs across two different fragments of one molecule"),
        ("UX", "number of unordered fragment pairs = sum over molecules of f*(f-1)/2"),
    ]
)

# name -> (dtype, shape). The order is the positional order of the network call.
INPUT_SPEC = OrderedDict(
    [
        ("g2d_x", ("float32", ("N", 546))),
        ("g2d_edge_index", ("int64", (2, "E"))),
        ("g2d_edge_attr", ("float32", ("E", 14))),
        ("g2d_pos", ("float32", ("N", 3))),
        ("g2d_pos_enc", ("float32", ("N", 20))),
        ("g2d_batch", ("int64", ("N",))),
        ("g3d_x", ("float32", ("N", 547))),
        ("g3d_edge_index", ("int64", (2, "E"))),
        ("g3d_edge_attr", ("float32", ("E", 15))),
        ("g3d_pos", ("float32", ("N", 3))),
        ("g3d_pos_enc", ("float32", ("N", 20))),
        ("g3d_batch", ("int64", ("N",))),
        ("physichem", ("float32", ("B", 16))),
        ("frag_label_idxs", ("int64", ("SF",))),
        ("frag_labels", ("int64", ("SF",))),
        ("hier_atom_node_idx", ("int64", ("SA",))),
        ("hier_frag_node_idx", ("int64", ("SF",))),
        ("hier_cum_frags_mol", ("int64", ("B+1",))),
        ("atom2d_edge_linear_idx", ("int64", ("EB",))),
        ("atom3d_edge_linear_idx", ("int64", ("EB",))),
        ("atom_path_cost_mtx", ("int32", ("B", "A", "A"))),
        ("frag_path_cost_mtx", ("int32", ("B", "F", "F"))),
        ("batch_frag2atom", ("int64", (3, "P"))),
        ("frag2atom_linear_idx", ("int64", ("P",))),
        ("frag_atom_counts", ("int64", ("B", "F", 1))),
        ("intra_pair_indices", ("int64", (3, "QI"))),
        ("intra_group_ids", ("int64", ("QI",))),
        ("intra_unique_groups", ("int64", ("UI",))),
        ("intra_group_batch_idx", ("int64", ("UI",))),
        ("intra_group_frag_idx", ("int64", ("UI",))),
        ("inter_pair_indices", ("int64", (3, "QX"))),
        ("inter_group_ids", ("int64", ("QX",))),
        ("inter_unique_groups", ("int64", ("UX",))),
        ("inter_group_batch_idx", ("int64", ("UX",))),
        ("inter_group_fi", ("int64", ("UX",))),
        ("inter_group_fj", ("int64", ("UX",))),
    ]
)
INPUT_NAMES = tuple(INPUT_SPEC)

OUTPUT_SPEC = OrderedDict(
    [
        ("emb_atom_single", ("float32", ("B", "A", 512))),
        ("emb_atom_pair", ("float32", ("B", "A", "A", 256))),
        ("emb_frag_single", ("float32", ("B", "F", 512))),
        ("emb_frag_pair", ("float32", ("B", "F", "F", 256))),
        ("emb_rep", ("float32", ("B", 512))),
        ("atom_node_mask", ("bool", ("B", "A"))),
        ("atom_edge_mask", ("bool", ("B", "A", "A"))),
        ("frag_node_mask", ("bool", ("B", "F"))),
        ("frag_edge_mask", ("bool", ("B", "F", "F"))),
    ]
)
OUTPUT_NAMES = tuple(OUTPUT_SPEC)

assert INPUT_NAMES == tuple(
    [f"g2d_{f}" for f in GRAPH_FIELDS]
    + [f"g3d_{f}" for f in GRAPH_FIELDS]
    + ["physichem"]
    + list(META_TENSOR_FIELDS)
)


def bind_dims(flat: Mapping[str, Tensor], spec=None) -> "OrderedDict[str, int]":
    """Check names, dtypes and shapes against the spec; return the value of each symbol.

    Raises ValueError on the first disagreement. spec defaults to INPUT_SPEC;
    pass OUTPUT_SPEC to check outputs.
    """
    spec = INPUT_SPEC if spec is None else spec
    if tuple(flat.keys()) != tuple(spec.keys()):
        raise ValueError(
            f"key mismatch: missing {sorted(set(spec) - set(flat))}, "
            f"unexpected {sorted(set(flat) - set(spec))}, or wrong order"
        )
    dims: "OrderedDict[str, int]" = OrderedDict()
    for name, (dtype, shape) in spec.items():
        tensor = flat[name]
        if str(tensor.dtype) != f"torch.{dtype}":
            raise ValueError(f"{name}: dtype {tensor.dtype}, expected {dtype}")
        if tensor.dim() != len(shape):
            raise ValueError(f"{name}: shape {tuple(tensor.shape)}, expected {shape}")
        for size, sym in zip(tensor.shape, shape):
            if isinstance(sym, int):
                if size != sym:
                    raise ValueError(
                        f"{name}: shape {tuple(tensor.shape)}, expected {shape}"
                    )
            elif sym == "B+1":
                if dims.setdefault("B", size - 1) != size - 1:
                    raise ValueError(f"{name}: size {size} disagrees with B+1")
            elif dims.setdefault(sym, size) != size:
                raise ValueError(
                    f"{name}: {sym}={size} disagrees with earlier {sym}={dims[sym]}"
                )
    return dims


def to_device(flat: Mapping[str, Tensor], device) -> "OrderedDict[str, Tensor]":
    """Copy of a flat dict with every tensor moved to device."""
    return OrderedDict((k, v.to(device)) for k, v in flat.items())


def describe(flat: Mapping[str, Tensor]) -> str:
    """One line per tensor: name, dtype, shape."""
    return "\n".join(
        f"{name:26s} {str(t.dtype).replace('torch.', ''):8s} {tuple(t.shape)}"
        for name, t in flat.items()
    )
