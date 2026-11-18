from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import glem_frontend as gf
from glem_frontend import LigandEmbedding, LigandForwardOutput

__all__ = ["load_embedder", "load_network", "Embedder", "LigandEmbedding", "LigandForwardOutput"]
__version__ = "0.2.1"


class TorchScriptNetwork:

    def __init__(self, module, input_names: Sequence[str], device: torch.device):
        self.module = module
        self.input_names = tuple(input_names)
        self.device = device

    def __call__(self, *tensors):
        if any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
            raise ValueError("GLEM-L inference requires float32 input tensors.")
        with (
            torch.no_grad(),
            torch.autocast(device_type=self.device.type, enabled=False),
            torch.jit.optimized_execution(False),
        ):
            return self.module(*tensors)


class Embedder:

    def __init__(self, network: TorchScriptNetwork, frontend: gf.GlemFrontend):
        self.network = network
        self.frontend = frontend
        self.device = network.device

    def embed_smiles(self, smiles, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        return self.frontend.embed_smiles(smiles, self.network, return_as=return_as, **kwargs)

    def embed_sdf(self, sdf_paths, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        return self.frontend.embed_sdf(sdf_paths, self.network, return_as=return_as, **kwargs)

    def embed_mols(self, mols, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        return self.frontend.embed_mols(mols, self.network, return_as=return_as, **kwargs)


def load_network(device: str | torch.device = "cpu") -> TorchScriptNetwork:
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu, cuda or cuda:N")
    directory = Path(__file__).resolve().parent / "artifacts"
    entry = json.loads((directory / "manifest.json").read_text())["torchscript"]
    module = torch.jit.load(str(directory / entry["name"]), map_location=device)
    module.eval()
    return TorchScriptNetwork(module, entry["input_names"], device)


def load_embedder(device: str | torch.device = "cpu", conformer_seed: int = 42) -> Embedder:
    """Load GLEM-L on 'cpu' or 'cuda'; returns an Embedder with embed_smiles, embed_sdf and embed_mols."""
    return Embedder(load_network(device), gf.GlemFrontend(conformer_seed=conformer_seed))
