"""Random-walk positional encoding of a graph, in plain torch."""

import torch
from torch import Tensor

from .graph import HierGraph


def random_walk_pe(edge_index: Tensor, num_nodes: int, walk_length: int) -> Tensor:
    """Return-probabilities of a random walk after 1..walk_length steps, per node.

    Follows the dense code path of torch_geometric 2.7.0 AddRandomWalkPE
    operation for operation. Shape (num_nodes, walk_length), float32.
    """
    row, col = edge_index

    value = torch.ones(edge_index.shape[1], dtype=torch.float32, device=row.device)
    value = (
        torch.zeros(num_nodes, dtype=torch.float32, device=row.device)
        .scatter_add_(0, row, value)
        .clamp(min=1)[row]
    )
    value = 1.0 / value

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=row.device)
    adj[row, col] = value
    loop_index = torch.arange(num_nodes, device=row.device)

    out = adj
    pe_list = [out[loop_index, loop_index]]
    for _ in range(walk_length - 1):
        out = out @ adj
        pe_list.append(out[loop_index, loop_index])

    return torch.stack(pe_list, dim=-1)


class RandomWalkPE:
    """Graph transform that stores the random-walk encoding in graph.pos_enc."""

    def __init__(self, walk_length: int = 20):
        self.walk_length = walk_length

    def __call__(self, graph: HierGraph) -> HierGraph:
        graph.pos_enc = random_walk_pe(
            graph.edge_index, graph.num_nodes, self.walk_length
        )
        return graph
