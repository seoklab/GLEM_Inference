"""GLEM-X float32 inference: ligand embeddings that see the ligand's surroundings.

GLEM-X embeds a target ligand together with nearby protein residues and
ligands from an mmCIF structure. It reuses the GLEM-L network file of the
glem_l package and adds one frozen head network. Needs the "glemx" extra.

    from glem_x import load_glemx
    glemx = load_glemx()
    emb = glemx.embed_cif("7qgw.cif", target_chain_id="K", return_as="atom")
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Sequence

import torch
from rdkit import Chem

import glem_frontend as gf
from glem_frontend import LigandEmbedding

from .model import (
    HEAD_INPUT_NAMES,
    GlemXRawOutput,
    HierTensor,
    PreparedComplex,
    forward_complexes,
    merge_views,
    select_view,
)

__all__ = [
    "EXTRA_HINT",
    "GlemX",
    "GlemXRawOutput",
    "HierTensor",
    "LigandEmbedding",
    "PreparedComplex",
    "load_glemx",
]
__version__ = "0.2.0"

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DATA = Path(__file__).resolve().parent / "data"
EXTRA_HINT = (
    "GLEM-X needs the optional 'glemx' dependencies (gmol-base, nurikit, scipy, pandas, pydantic). "
    "Install them with: pip install '.[glemx]' from the source tree, or "
    "pip install '<path to the glem_inference wheel>[glemx]' for a wheel."
)


def _structure_module():
    """The mmCIF module, or ImportError naming the glemx extra when its dependencies are missing."""
    try:
        return importlib.import_module(f"{__name__}.structure")
    except ImportError as exc:
        raise ImportError(f"{EXTRA_HINT} ({exc})") from exc


class HeadNetwork:
    """Run the frozen GLEM-X head without gradients, autocast or JIT re-optimization."""

    def __init__(self, module, input_names: Sequence[str], device: torch.device):
        self.module = module
        self.input_names = tuple(input_names)
        self.device = device

    def __call__(self, *tensors):
        if any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
            raise ValueError("GLEM-X inference requires float32 input tensors.")
        with (
            torch.no_grad(),
            torch.autocast(device_type=self.device.type, enabled=False),
            torch.jit.optimized_execution(False),
        ):
            return self.module(*tensors)


class GlemX:
    """Embed target ligands with their context through GLEM-L and the GLEM-X head.

    return_as selects "mol", "atom", "frag", "hierarchical" (adds coord) or
    "raw". complexes_per_call limits complexes per network call; None sends
    one batch. A SMILES, SDF or Mol input is a complex without context.
    """

    def __init__(self, glem_l_network, head: HeadNetwork, frontend: gf.GlemFrontend, ccd_path: str | Path):
        self.glem_l = glem_l_network
        self.head = head
        self.frontend = frontend
        self.device = head.device
        self.ccd_path = Path(ccd_path)
        self._ccd = None

    @property
    def ccd(self) -> dict:
        """The Chemical Component Dictionary, loaded on first use (tens of seconds, a few GB)."""
        if self._ccd is None:
            self._ccd = _structure_module().load_ccd(self.ccd_path)
        return self._ccd

    def _featurize(self, mol: Chem.Mol):
        return self.frontend.preparator.mol_to_graphs(mol)

    def _ligand_only(self, mols: Sequence[Chem.Mol]) -> list[PreparedComplex]:
        return [
            PreparedComplex(molecules=[self._featurize(m)], unresolved_atom_idxs=[[]], smiles=[Chem.MolToSmiles(m)])
            for m in mols
        ]

    def _from_members(self, members) -> PreparedComplex:
        from .complexes import filled_mol

        return PreparedComplex(
            molecules=[self._featurize(filled_mol(m)) for m in members.members],
            unresolved_atom_idxs=[list(m.unresolved_atom_idxs) for m in members.members],
            smiles=[m.smiles for m in members.members],
            inter_bonds=members.inter_bonds,
            inter_graph_edges=members.inter_graph_edges,
            num_polymer_residues=members.num_polymer_residues,
            pdb_id=members.pdb_id,
        )

    def prepare_smiles(self, smiles: Sequence[str] | str, conformer_seed: int | None = None) -> list[PreparedComplex]:
        """One complex without context per SMILES; conformers use the seeded generator."""
        items = [smiles] if isinstance(smiles, str) else list(smiles)
        prep = self.frontend.preparator
        return self._ligand_only([prep._normalize_to_mols(s, "smiles", conformer_seed)[0] for s in items])

    def prepare_sdf(self, sdf_paths, strict: bool | None = None) -> list[PreparedComplex]:
        """One complex without context per record of each structure file."""
        items = [sdf_paths] if isinstance(sdf_paths, (str, Path)) else list(sdf_paths)
        prep = self.frontend.preparator
        return self._ligand_only([m for p in items for m in prep._normalize_to_mols(p, "sdf", strict=strict)])

    def prepare_mols(self, mols, conformer_seed: int | None = None) -> list[PreparedComplex]:
        """One complex without context per heavy-atom Mol; a Mol without conformer gets a seeded one."""
        items = [mols] if isinstance(mols, Chem.Mol) else list(mols)
        prep = self.frontend.preparator
        return self._ligand_only([prep._normalize_to_mols(m, "mol", conformer_seed)[0] for m in items])

    def prepare_cif(
        self,
        cif_path: str | Path,
        target_chain_id: str,
        target_comp_id: str | None = None,
        threshold_dist: float = 7.0,
        max_context: int | None = 48,
    ) -> PreparedComplex:
        """Complex around the ligand whose label_asym_id is target_chain_id in an mmCIF file."""
        structure = _structure_module()
        members = structure.complex_from_cif(
            cif_path, target_chain_id, self.ccd, self.frontend.preparator.mol2graph3D,
            target_comp_id=target_comp_id, threshold_dist=threshold_dist, max_context=max_context,
        )
        return self._from_members(members)

    def prepare_structure(
        self,
        structure_path: str | Path,
        target_ligand,
        threshold_dist: float = 7.0,
        max_context: int | None = 48,
    ) -> PreparedComplex:
        """Complex around a ligand (SDF path or Mol, in the structure's frame) and an mmCIF without it."""
        structure = _structure_module()
        members = structure.complex_from_structure(
            structure_path, target_ligand, self.ccd, self.frontend.preparator.mol2graph3D,
            threshold_dist=threshold_dist, max_context=max_context,
        )
        return self._from_members(members)

    def embed_complexes(
        self,
        complexes: Sequence[PreparedComplex],
        return_as: str = "mol",
        complexes_per_call: int | None = None,
    ) -> LigandEmbedding | GlemXRawOutput:
        """Embed prepared complexes; results follow input order.

        With complexes_per_call set, each group of that many complexes is one
        batch; "raw" then requires that a single batch suffices.
        """
        complexes = list(complexes)
        if not complexes:
            raise ValueError("Cannot embed zero complexes.")
        if complexes_per_call is None:
            complexes_per_call = len(complexes)
        if complexes_per_call < 1:
            raise ValueError("complexes_per_call must be None or at least 1")
        groups = [complexes[i : i + complexes_per_call] for i in range(0, len(complexes), complexes_per_call)]
        if return_as == "raw" and len(groups) > 1:
            raise ValueError("return_as='raw' needs all complexes in one call; set complexes_per_call=None.")
        views = []
        for group in groups:
            raw = forward_complexes(group, self.glem_l, self.head, self.device)
            if return_as == "raw":
                return raw
            views.append(select_view(raw, return_as))
            del raw
        return views[0] if len(views) == 1 else merge_views(views)

    def embed_smiles(self, smiles, return_as="mol", conformer_seed=None, complexes_per_call=None):
        """Embed SMILES strings as ligands without context."""
        return self.embed_complexes(self.prepare_smiles(smiles, conformer_seed), return_as, complexes_per_call)

    def embed_sdf(self, sdf_paths, return_as="mol", strict=None, complexes_per_call=None):
        """Embed every record of .sdf / .sd / .mol / .mol2 files (optionally .gz) as ligands without context."""
        return self.embed_complexes(self.prepare_sdf(sdf_paths, strict), return_as, complexes_per_call)

    def embed_mols(self, mols, return_as="mol", conformer_seed=None, complexes_per_call=None):
        """Embed sanitized heavy-atom RDKit Mols as ligands without context."""
        return self.embed_complexes(self.prepare_mols(mols, conformer_seed), return_as, complexes_per_call)

    def embed_cif(self, cif_path, target_chain_id, target_comp_id=None, return_as="mol", threshold_dist=7.0, max_context=48):
        """Embed the ligand with label_asym_id target_chain_id in an mmCIF file, with its context."""
        complex_ = self.prepare_cif(cif_path, target_chain_id, target_comp_id, threshold_dist, max_context)
        return self.embed_complexes([complex_], return_as)

    def embed_structure(self, structure_path, target_ligand, return_as="mol", threshold_dist=7.0, max_context=48):
        """Embed a ligand (SDF path or Mol in the structure's frame) with context from an mmCIF without it."""
        complex_ = self.prepare_structure(structure_path, target_ligand, threshold_dist, max_context)
        return self.embed_complexes([complex_], return_as)


def load_glemx(
    device: str | torch.device = "cpu",
    conformer_seed: int = 42,
    head_path: str | Path | None = None,
    ccd_path: str | Path | None = None,
) -> GlemX:
    """Load the shared GLEM-L network file, the GLEM-X head file and the bundled CCD.

    head_path and ccd_path replace the packaged files. Raises ImportError
    naming the glemx extra when its dependencies are missing.
    """
    _structure_module()
    import glem_l

    device = torch.device(device)
    manifest = json.loads((ARTIFACTS / "manifest.json").read_text())
    entry = manifest["torchscript"]
    module = torch.jit.load(str(head_path or ARTIFACTS / entry["name"]), map_location=device)
    module.eval()
    head = HeadNetwork(module, entry["input_names"], device)
    if tuple(entry["input_names"]) != HEAD_INPUT_NAMES:
        raise ValueError("head manifest input names differ from the glue's input order")
    return GlemX(
        glem_l.load_network(device),
        head,
        gf.GlemFrontend(conformer_seed=conformer_seed),
        ccd_path or DATA / manifest["ccd"]["name"],
    )
