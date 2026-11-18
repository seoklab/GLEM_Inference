"""GLEM-L float32 inference with a bundled frozen network and weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import glem_frontend as gf
from glem_frontend import LigandEmbedding, LigandForwardOutput

__all__ = ["load_embedder", "load_network", "Embedder", "LigandEmbedding", "LigandForwardOutput"]
__version__ = "0.2.0"


class TorchScriptNetwork:
    """Run the frozen network without gradients or JIT re-optimization.

    Floating-point inputs must be float32. Autocast is disabled for inference.
    """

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
    """Embed molecules with the packaged frontend and frozen network.

    return_as selects mol, atom, frag, hierarchical or raw output.
    molecules_per_call limits the number of molecules per network call.
    """

    def __init__(self, network: TorchScriptNetwork, frontend: gf.GlemFrontend):
        self.network = network
        self.frontend = frontend
        self.device = network.device

    def embed_smiles(self, smiles, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        """Embed one SMILES string or a sequence, preserving input order."""
        return self.frontend.embed_smiles(smiles, self.network, return_as=return_as, **kwargs)

    def embed_sdf(self, sdf_paths, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        """Embed all readable records from one or more structure files."""
        return self.frontend.embed_sdf(sdf_paths, self.network, return_as=return_as, **kwargs)

    def embed_mols(self, mols, return_as="mol", **kwargs) -> LigandEmbedding | LigandForwardOutput:
        """Embed sanitized heavy-atom RDKit molecules with assigned stereochemistry.

        Explicit hydrogen atoms are rejected. Existing stereo is preserved;
        molecules without conformers receive coordinates without stereo reassignment.
        """
        return self.frontend.embed_mols(mols, self.network, return_as=return_as, **kwargs)


def load_network(device: str | torch.device = "cpu") -> TorchScriptNetwork:
    """Load the packaged frozen GLEM-L network on CPU, CUDA or cuda:N."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu, cuda or cuda:N")
    directory = Path(__file__).resolve().parent / "artifacts"
    entry = json.loads((directory / "manifest.json").read_text())["torchscript"]
    module = torch.jit.load(str(directory / entry["name"]), map_location=device)
    module.eval()
    return TorchScriptNetwork(module, entry["input_names"], device)


def load_embedder(device: str | torch.device = "cpu", conformer_seed: int = 42) -> Embedder:
    """Load packaged frozen weights on CPU or CUDA, including cuda:N.

    No checkpoint, external configuration or model download is required.
    The conformer seed defaults to 42; inference uses float32.
    """
    return Embedder(load_network(device), gf.GlemFrontend(conformer_seed=conformer_seed))
