"""Entry points: molecules plus a network callable -> embeddings.

The network is any callable that takes the flat input tensors positionally
and returns the 9 flat output tensors (a sequence in contract order or a
mapping by name). This module never imports or builds a network.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
from rdkit import Chem
from torch import Tensor

from .batching import MolBatchInfo
from .contract import INPUT_NAMES, OUTPUT_NAMES, OUTPUT_SPEC, bind_dims
from .output import (
    LigandEmbedding,
    LigandForwardOutput,
    as_flat_outputs,
    pack_flat_outputs,
    select_return,
)
from .preparation import (
    InputPreparator,
    PreparedBatch,
    PreparedMolecule,
    build_graph_converters,
    default_vocab_paths,
)

Network = Callable[..., "Mapping[str, Tensor] | Sequence[Tensor]"]

# Mask that marks the unpadded region of each float output.
_VALID_MASK_OF = {
    "emb_atom_single": "atom_node_mask",
    "emb_atom_pair": "atom_edge_mask",
    "emb_frag_single": "frag_node_mask",
    "emb_frag_pair": "frag_edge_mask",
}


def network_device(network) -> torch.device | None:
    """Device of the network: its .device attribute, else its first parameter, else None."""
    device = getattr(network, "device", None)
    if isinstance(device, (str, torch.device)):
        return torch.device(device)
    parameters = getattr(network, "parameters", None)
    if callable(parameters):
        try:
            first = next(iter(parameters()), None)
        except Exception:
            first = None
        if first is not None:
            return first.device
    return None


def run_network(
    network: Network,
    flat_inputs: Mapping[str, Tensor],
    device: str | torch.device | None = None,
) -> "OrderedDict[str, Tensor]":
    """Call network on flat inputs without gradients; return its 9 outputs by name.

    Passes the tensors named by network.input_names (default: all 36 in
    contract order) positionally, moved to device (default: network_device).
    Outputs stay on the device the network returned them on.
    """
    names = tuple(getattr(network, "input_names", None) or INPUT_NAMES)
    if device is None:
        device = network_device(network)
    args = [
        flat_inputs[name] if device is None else flat_inputs[name].to(device)
        for name in names
    ]
    with torch.no_grad():
        return as_flat_outputs(network(*args))


def check_outputs(outputs: Mapping[str, Tensor], info: MolBatchInfo) -> None:
    """Raise ValueError when outputs disagree with the contract or with the batch.

    Checks dtypes and shapes, and that the node masks count exactly the atoms
    and fragments the front end prepared.
    """
    dims = bind_dims(outputs, OUTPUT_SPEC)
    atom_counts = info.atom_counts.cpu()
    frag_counts = info.frag_counts.cpu()
    expected = {
        "B": info.num_molecules,
        "A": int(atom_counts.max()),
        "F": int(frag_counts.max()),
    }
    if any(dims[k] != v for k, v in expected.items()):
        raise ValueError(
            f"network output sizes {dict(dims)} do not match the prepared "
            f"batch {expected}"
        )
    for mask, counts in (
        ("atom_node_mask", atom_counts),
        ("frag_node_mask", frag_counts),
    ):
        if not torch.equal(outputs[mask].sum(dim=1).cpu(), counts):
            raise ValueError(f"network output {mask} disagrees with the prepared batch")


def _pad_to(tensor: Tensor, shape: Sequence[int]) -> Tensor:
    """Copy tensor into the leading corner of a zero tensor of the given shape."""
    out = tensor.new_zeros(tuple(shape))
    out[tuple(slice(0, s) for s in tensor.shape)] = tensor
    return out


def merge_outputs(
    chunks: Sequence[Mapping[str, Tensor]],
) -> "OrderedDict[str, Tensor]":
    """Stack the outputs of several network calls into one padded batch.

    Every chunk is padded to the largest atom and fragment count; padded
    positions of the float outputs are set to zero and of the masks to False.
    """
    sizes = {
        "A": max(c["atom_node_mask"].shape[1] for c in chunks),
        "F": max(c["frag_node_mask"].shape[1] for c in chunks),
    }
    merged: "OrderedDict[str, Tensor]" = OrderedDict()
    for name in OUTPUT_NAMES:
        parts = []
        for chunk in chunks:
            tensor = chunk[name]
            if name in _VALID_MASK_OF:
                valid = chunk[_VALID_MASK_OF[name]].unsqueeze(-1)
                tensor = tensor.masked_fill(~valid, 0)
            shape = [
                sizes.get(sym, size) if isinstance(sym, str) else size
                for size, sym in zip(tensor.shape, OUTPUT_SPEC[name][1])
            ]
            parts.append(_pad_to(tensor, shape))
        merged[name] = torch.cat(parts, dim=0)
    return merged


def merge_infos(infos: Sequence[MolBatchInfo]) -> MolBatchInfo:
    """Concatenate the batch information of consecutive chunks."""
    return MolBatchInfo(
        atom_counts=torch.cat([i.atom_counts for i in infos]),
        frag_counts=torch.cat([i.frag_counts for i in infos]),
        smiles=[s for i in infos for s in i.smiles],
        frag_smiles=[s for i in infos for s in i.frag_smiles],
        fragments=[f for i in infos for f in i.fragments],
    )


class GlemFrontend:
    """Preprocessing and postprocessing around a GLEM-L network callable.

    Builds the featurizers once from the packaged vocabularies (or the given
    paths). Each embed_* method prepares the flat inputs, calls the network
    and returns the view selected by return_as.
    """

    def __init__(
        self,
        atom_vocab_path: str | Path | None = None,
        bond_vocab_path: str | Path | None = None,
        frag_vocab_path: str | Path | None = None,
        physichem_props: list[str] | None = None,
        conformer_seed: int | None = None,
        strict: bool = False,
        use_conf_gen: bool = True,
        use_physichem: bool = True,
    ):
        if (
            atom_vocab_path is None
            or bond_vocab_path is None
            or frag_vocab_path is None
        ):
            defaults = default_vocab_paths()
            atom_vocab_path = atom_vocab_path or defaults[0]
            bond_vocab_path = bond_vocab_path or defaults[1]
            frag_vocab_path = frag_vocab_path or defaults[2]
        mol2g2d, mol2g3d, transform = build_graph_converters(
            atom_vocab_path,
            bond_vocab_path,
            frag_vocab_path,
            physichem_props,
        )
        self.preparator = InputPreparator(
            mol2g2d,
            mol2g3d,
            transform,
            conformer_seed=conformer_seed,
            strict=strict,
            use_conf_gen=use_conf_gen,
            use_physichem=use_physichem,
        )

    def prepare_smiles(
        self, smiles: Sequence[str] | str, conformer_seed: int | None = None
    ) -> PreparedBatch:
        """Flat inputs of one batch holding every SMILES string."""
        return self.preparator.prepare_molecules(
            _as_list(smiles), input_type="smiles", conformer_seed=conformer_seed
        )

    def prepare_sdf(
        self, paths: Sequence[str | Path] | str | Path, strict: bool | None = None
    ) -> PreparedBatch:
        """Flat inputs of one batch holding every record of every structure file."""
        return self.preparator.prepare_molecules(
            _as_list(paths), input_type="sdf", strict=strict
        )

    def prepare_mols(
        self, mols: Sequence[Chem.Mol] | Chem.Mol, conformer_seed: int | None = None
    ) -> PreparedBatch:
        """Prepare sanitized heavy-atom Mols with stereo already assigned.

        Explicit hydrogen atoms are rejected; missing conformers are generated.
        """
        return self.preparator.prepare_molecules(
            _as_list(mols), input_type="mol", conformer_seed=conformer_seed
        )

    def forward(
        self,
        inputs: PreparedBatch,
        network: Network,
        return_as: str = "mol",
        pooling: str | None = None,
        device: str | torch.device | None = None,
    ) -> LigandEmbedding | LigandForwardOutput:
        """Run the network on one prepared batch and select the return_as view."""
        outputs = run_network(network, inputs.flat_inputs, device)
        check_outputs(outputs, inputs.info)
        return select_return(
            pack_flat_outputs(outputs, inputs.info), return_as, pooling=pooling
        )

    def embed_prepared(
        self,
        molecules: Sequence[PreparedMolecule],
        network: Network,
        return_as: str = "mol",
        pooling: str | None = None,
        device: str | torch.device | None = None,
        molecules_per_call: int | None = None,
    ) -> LigandEmbedding | LigandForwardOutput:
        """Embed featurized molecules, in one network call or several.

        molecules_per_call=None sends all molecules as one batch. An integer
        k sends k molecules per call. The mol view retains only final vectors;
        other views merge full outputs and zero padded positions.
        """
        if molecules_per_call is None:
            return self.forward(
                self.preparator.collate(molecules),
                network,
                return_as,
                pooling,
                device,
            )
        if molecules_per_call < 1:
            raise ValueError("molecules_per_call must be None or at least 1")

        outputs, infos, vectors = [], [], []
        for start in range(0, len(molecules), molecules_per_call):
            batch = self.preparator.collate(
                molecules[start : start + molecules_per_call]
            )
            out = run_network(network, batch.flat_inputs, device)
            check_outputs(out, batch.info)
            if return_as == "mol":
                vectors.append(
                    select_return(pack_flat_outputs(out, batch.info), "mol", pooling).mol
                )
                del out
            else:
                outputs.append(out)
                infos.append(batch.info)
        if vectors:
            return LigandEmbedding(mol=torch.cat(vectors, dim=0))
        if not outputs:
            raise ValueError("Cannot embed zero molecules.")
        return select_return(
            pack_flat_outputs(merge_outputs(outputs), merge_infos(infos)),
            return_as,
            pooling=pooling,
        )

    def embed_smiles(
        self,
        smiles: Sequence[str] | str,
        network: Network,
        return_as: str = "mol",
        pooling: str | None = None,
        conformer_seed: int | None = None,
        device: str | torch.device | None = None,
        molecules_per_call: int | None = None,
    ) -> LigandEmbedding | LigandForwardOutput:
        """Embed one or more SMILES strings."""
        molecules = self.preparator.featurize_molecules(
            _as_list(smiles), input_type="smiles", conformer_seed=conformer_seed
        )
        return self.embed_prepared(
            molecules, network, return_as, pooling, device, molecules_per_call
        )

    def embed_sdf(
        self,
        sdf_paths: Sequence[str | Path] | str | Path,
        network: Network,
        return_as: str = "mol",
        pooling: str | None = None,
        strict: bool | None = None,
        device: str | torch.device | None = None,
        molecules_per_call: int | None = None,
    ) -> LigandEmbedding | LigandForwardOutput:
        """Embed structure files (.sdf / .sd / .mol / .mol2, optionally .gz).

        Every record of a multi-record file is embedded, so the batch
        dimension counts molecules, not files.
        """
        molecules = self.preparator.featurize_molecules(
            _as_list(sdf_paths), input_type="sdf", strict=strict
        )
        return self.embed_prepared(
            molecules, network, return_as, pooling, device, molecules_per_call
        )

    def embed_mols(
        self,
        mols: Sequence[Chem.Mol] | Chem.Mol,
        network: Network,
        return_as: str = "mol",
        pooling: str | None = None,
        conformer_seed: int | None = None,
        device: str | torch.device | None = None,
        molecules_per_call: int | None = None,
    ) -> LigandEmbedding | LigandForwardOutput:
        """Embed sanitized heavy-atom Mols with stereo already assigned.

        Explicit hydrogen atoms are rejected; stereo tags are preserved.
        conformer_seed applies only to Mols without a conformer.
        """
        molecules = self.preparator.featurize_molecules(
            _as_list(mols), input_type="mol", conformer_seed=conformer_seed
        )
        return self.embed_prepared(
            molecules, network, return_as, pooling, device, molecules_per_call
        )


def _as_list(items) -> list:
    """A list of the items; one string, path or Mol becomes a one-element list."""
    if isinstance(items, (str, Path, Chem.Mol)):
        return [items]
    return list(items)


_DEFAULT_FRONTEND: GlemFrontend | None = None


def default_frontend() -> GlemFrontend:
    """The process-wide GlemFrontend built from the packaged vocabularies."""
    global _DEFAULT_FRONTEND
    if _DEFAULT_FRONTEND is None:
        _DEFAULT_FRONTEND = GlemFrontend()
    return _DEFAULT_FRONTEND


def embed_smiles(
    smiles: Sequence[str] | str,
    network: Network,
    return_as: str = "mol",
    pooling: str | None = None,
    conformer_seed: int | None = None,
    device: str | torch.device | None = None,
    molecules_per_call: int | None = None,
    frontend: GlemFrontend | None = None,
) -> LigandEmbedding | LigandForwardOutput:
    """Embed SMILES strings with the given network callable.

    return_as is "mol", "atom", "frag", "hierarchical" or "raw". frontend
    defaults to default_frontend().
    """
    return (frontend or default_frontend()).embed_smiles(
        smiles, network, return_as, pooling, conformer_seed, device, molecules_per_call
    )


def embed_sdf(
    sdf_paths: Sequence[str | Path] | str | Path,
    network: Network,
    return_as: str = "mol",
    pooling: str | None = None,
    strict: bool | None = None,
    device: str | torch.device | None = None,
    molecules_per_call: int | None = None,
    frontend: GlemFrontend | None = None,
) -> LigandEmbedding | LigandForwardOutput:
    """Embed structure files with the given network callable."""
    return (frontend or default_frontend()).embed_sdf(
        sdf_paths, network, return_as, pooling, strict, device, molecules_per_call
    )


def embed_mols(
    mols: Sequence[Chem.Mol] | Chem.Mol,
    network: Network,
    return_as: str = "mol",
    pooling: str | None = None,
    conformer_seed: int | None = None,
    device: str | torch.device | None = None,
    molecules_per_call: int | None = None,
    frontend: GlemFrontend | None = None,
) -> LigandEmbedding | LigandForwardOutput:
    """Embed RDKit Mol objects with the given network callable."""
    return (frontend or default_frontend()).embed_mols(
        mols, network, return_as, pooling, conformer_seed, device, molecules_per_call
    )
