"""GLEM-X checks against golden views of the original training-code pipeline.

Goldens in data/glemx come from the GLEM-X training-code pipeline, not this
package. On the CPU, thread count and torch build of data/glemx/goldens.json
views must match bitwise; elsewhere within GOLDEN_ATOL. Needs the glemx extra.
"""

import gzip
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem
from rdkit.Geometry import Point3D

from glem_l.cli import main

DATA = Path(__file__).resolve().parent / "data" / "glemx"
THREADS = 8
# Torch builds measured to reproduce the goldens bitwise on the golden CPU.
BITWISE_TORCH_BUILDS = {"2.8.0+cu129", "2.8.0+cpu"}
# Per-view absolute tolerance: about 10x the worst Intel Xeon Gold 6338 difference on these goldens at 8 threads.
GOLDEN_ATOL = {"mol": 1.5e-2, "atom": 3e-2, "frag": 1.5e-2, "coord": 1e-5}
HAS_EXTRA = all(importlib.util.find_spec(name) is not None for name in ("gmol", "nuri", "scipy", "pandas", "pydantic"))
SKIP_REASON = "GLEM-X tests need the glemx extra: pip install '.[glemx]'"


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


def restore(molblock: str, coords: torch.Tensor) -> Chem.Mol:
    """Rebuild a stored molecule and set its float64 conformer coordinates."""
    mol = Chem.MolFromMolBlock(molblock)
    conformer = mol.GetConformer()
    for i, xyz in enumerate(coords.tolist()):
        conformer.SetAtomPosition(i, Point3D(*xyz))
    return mol


@unittest.skipUnless(HAS_EXTRA, SKIP_REASON)
class GlemXGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from glem_x import load_glemx

        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(THREADS)
        cls.folder = tempfile.TemporaryDirectory()
        for packed in DATA.glob("*.cif.gz"):
            with gzip.open(packed, "rb") as src, open(Path(cls.folder.name) / packed.name[:-3], "wb") as dst:
                shutil.copyfileobj(src, dst)
        cls.glemx = load_glemx(device="cpu")

    @classmethod
    def tearDownClass(cls):
        del cls.glemx
        cls.folder.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def prepare(self, part: dict):
        """Prepared complexes of one stored input group."""
        if part["kind"] == "smiles":
            mols = [restore(b, c) for b, c in zip(part["molblocks"], part["coords"])]
            return self.glemx.prepare_mols(mols)
        cif = Path(self.folder.name) / part["cif"][: -len(".gz")]
        if part["kind"] == "cif":
            return [self.glemx.prepare_cif(cif, part["chain"])]
        return [self.glemx.prepare_structure(cif, DATA / part["target_sdf"])]

    def test_golden_views(self):
        goldens = json.loads((DATA / "goldens.json").read_text())
        meta = goldens["meta"]
        bitwise = (cpu_model() == meta["cpu_model"] and torch.__version__ in BITWISE_TORCH_BUILDS
                   and torch.get_num_threads() == meta["threads"])
        mode = "bitwise" if bitwise else "tolerance"
        for name, case in goldens["cases"].items():
            with self.subTest(case=name):
                golden = torch.load(DATA.parent / case["file"], map_location="cpu", weights_only=True)
                complexes = [c for part in golden["parts"] for c in self.prepare(part)]
                self.assertEqual([c.num_members for c in complexes], golden["complex_len"])
                actual = self.glemx.embed_complexes(complexes, return_as="hierarchical")
                worst = 0.0
                for field, reference in golden["view"].items():
                    tensor = getattr(actual, field).cpu()
                    self.assertEqual(tensor.shape, reference.shape, field)
                    if tensor.dtype == torch.bool or bitwise:
                        self.assertTrue(torch.equal(tensor, reference), field)
                    else:
                        torch.testing.assert_close(tensor, reference, rtol=0, atol=GOLDEN_ATOL[field], msg=field)
                    if tensor.dtype != torch.bool:
                        worst = max(worst, float((tensor.double() - reference.double()).abs().max()))
                print(f"{name}: hierarchical view matched ({mode}); max absolute difference {worst:.3e}")

    def test_views_agree(self):
        complexes = self.prepare({"kind": "cif", "cif": "7qgw_unres_K.cif.gz", "chain": "K"})
        hier = self.glemx.embed_complexes(complexes, return_as="hierarchical")
        for view in ("mol", "atom", "frag"):
            out = self.glemx.embed_complexes(complexes, return_as=view)
            self.assertTrue(torch.equal(out.mol, hier.mol))
            if view != "mol":
                self.assertTrue(torch.equal(getattr(out, view), getattr(hier, view)))
        raw = self.glemx.embed_complexes(complexes, return_as="raw")
        self.assertEqual([c["role"] for c in raw.glem_l_calls], ["context", "target"])
        self.assertTrue(torch.equal(raw.node_emb.mol[:, 0, 0], hier.mol))

    def test_chunked_ligand_batch(self):
        smiles = ["CCO", "C", "c1ccccc1O"]
        whole = self.glemx.embed_smiles(smiles, return_as="atom")
        chunked = self.glemx.embed_smiles(smiles, return_as="atom", complexes_per_call=2)
        self.assertEqual(chunked.atom.shape, whole.atom.shape)
        self.assertTrue(torch.equal(chunked.atom_mask, whole.atom_mask))
        torch.testing.assert_close(chunked.mol, whole.mol, rtol=0, atol=1e-4)
        with self.assertRaises(ValueError):
            self.glemx.embed_smiles(smiles, return_as="raw", complexes_per_call=2)

    def test_pdb_refused(self):
        with tempfile.NamedTemporaryFile(suffix=".pdb") as handle:
            with self.assertRaisesRegex(ValueError, "PDB files are not supported"):
                self.glemx.embed_cif(handle.name, "A")


class GlemXWithoutExtraTests(unittest.TestCase):
    def test_missing_extra_names_it(self):
        import glem_x

        with patch.dict(sys.modules, {"glem_x.structure": None}):
            with self.assertRaisesRegex(ImportError, r"pip install '\.\[glemx\]'"):
                glem_x.load_glemx()

    def test_cli_glemx_arguments(self):
        bad = (
            ["--cif", "x.cif", "--chain", "A"],
            ["--model", "glem-x", "--cif", "x.cif"],
            ["--model", "glem-x", "--cif", "x.cif", "--chain", "A", "--target-sdf", "t.sdf"],
            ["--model", "glem-x", "--smiles", "C", "--chain", "A"],
        )
        for args in bad:
            with self.subTest(args=args), patch("sys.stderr", new_callable=io.StringIO), \
                    patch("glem_x.load_glemx") as loader, self.assertRaises(SystemExit):
                main([*args, "--output", "unused.npy"])
            loader.assert_not_called()

    def test_cli_glemx_cif(self):
        from glem_frontend import LigandEmbedding

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "x.npy"
            with patch("glem_x.load_glemx") as loader, patch("sys.stdout", new_callable=io.StringIO):
                loader.return_value.embed_cif.return_value = LigandEmbedding(torch.ones(1, 512))
                args = ["--model", "glem-x", "--cif", "s.cif", "--chain", "K", "--cutoff", "6", "--output", str(output)]
                self.assertEqual(main(args), 0)
                loader.return_value.embed_cif.assert_called_once_with(
                    Path("s.cif"), "K", target_comp_id=None, return_as="mol", threshold_dist=6.0, max_context=48)
            array = np.load(output, allow_pickle=False)
            self.assertEqual((array.shape, array.dtype), ((1, 512), np.float32))


if __name__ == "__main__":
    unittest.main()
