"""CPU checks of the bundled network against golden outputs of the training code.

Goldens in data/ come from the training-code featurizer and network, not this package.
On the CPU and thread count in data/goldens.json with a torch build in
BITWISE_TORCH_BUILDS outputs must match bitwise; elsewhere within GOLDEN_ATOL.
"""

import json
import unittest
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Geometry import Point3D

from glem_l import load_embedder

DATA = Path(__file__).resolve().parent / "data"
THREADS = 2
# Torch builds measured to reproduce the goldens bitwise on the golden CPU.
BITWISE_TORCH_BUILDS = {"2.8.0+cu129", "2.8.0+cpu"}
RAW_FIELDS = {
    "emb_atom_single": "emb_atom_single",
    "emb_atom_pair": "emb_atom_pair",
    "emb_frag_single": "emb_frag_single",
    "emb_frag_pair": "emb_frag_pair",
    "emb_rep": "emb_rep",
    "atom_node_mask": "atom_n_mask",
    "atom_edge_mask": "atom_e_mask",
    "frag_node_mask": "frag_n_mask",
    "frag_edge_mask": "frag_e_mask",
}
# Per-output absolute tolerance: ~10x the worst Intel Xeon Gold 6338/6252N difference at 1, 2, 8 threads.
GOLDEN_ATOL = {
    "emb_atom_single": 1e-3,
    "emb_atom_pair": 5e-5,
    "emb_frag_single": 5e-5,
    "emb_frag_pair": 5e-5,
    "emb_rep": 5e-5,
}


def cpu_model() -> str:
    """The first 'model name' of /proc/cpuinfo, or 'unknown'."""
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def restore(binary: torch.Tensor, coords: torch.Tensor) -> Chem.Mol:
    """Rebuild a stored RDKit molecule and set its float64 conformer coordinates."""
    mol = Chem.Mol(binary.numpy().tobytes())
    conformer = mol.GetConformer()
    for i, xyz in enumerate(coords.tolist()):
        conformer.SetAtomPosition(i, Point3D(*xyz))
    return mol


class NumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(THREADS)
        cls.embedder = load_embedder(device="cpu")

    @classmethod
    def tearDownClass(cls):
        del cls.embedder
        torch.set_num_threads(cls.previous_threads)

    def test_bundled_golden_outputs(self):
        goldens = json.loads((DATA / "goldens.json").read_text())
        meta = goldens["meta"]
        bitwise = (cpu_model() == meta["cpu_model"] and torch.__version__ in BITWISE_TORCH_BUILDS
                   and torch.get_num_threads() == meta["threads"])
        mode = "bitwise" if bitwise else "tolerance"
        for name, case in goldens["cases"].items():
            with self.subTest(case=name):
                data = torch.load(DATA / case["file"], map_location="cpu", weights_only=True)
                mols = [restore(b, c) for b, c in zip(data["mol_binaries"], data["coords"])]
                self.assertEqual([Chem.MolToSmiles(m) for m in mols], case["smiles"])
                actual = self.embedder.embed_mols(mols, return_as="raw")
                worst = 0.0
                for tensor_name, field in RAW_FIELDS.items():
                    tensor = getattr(actual, field).cpu()
                    reference = data["flat_outputs"][tensor_name]
                    if tensor.dtype == torch.bool or bitwise:
                        self.assertEqual(tensor.shape, reference.shape, tensor_name)
                        self.assertTrue(torch.equal(tensor, reference), tensor_name)
                    else:
                        torch.testing.assert_close(tensor, reference, rtol=0, atol=GOLDEN_ATOL[tensor_name], msg=tensor_name)
                    if tensor.dtype != torch.bool:
                        worst = max(worst, float((tensor.double() - reference.double()).abs().max()))
                print(f"{name}: nine tensors matched ({mode}); max absolute difference {worst:.3e}")

    def test_real_chunked_molecule_pooling(self):
        smiles = ["CCO", "C"]
        for pooling in (None, "mean", "sum"):
            with self.subTest(pooling=pooling):
                complete = self.embedder.embed_smiles(smiles, pooling=pooling)
                chunked = self.embedder.embed_smiles(smiles, pooling=pooling, molecules_per_call=1)
                torch.testing.assert_close(chunked.mol, complete.mol, rtol=0, atol=1e-4)
                self.assertEqual(chunked.mol.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
