"""Small CPU regressions for chunking, float32 inputs and molecule preparation."""

import io
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem

from glem_frontend import GlemFrontend, LigandEmbedding, LigandForwardOutput, MolBatchInfo
from glem_frontend.output import select_return
from glem_frontend.preparation import InputPreparator
from glem_frontend.random_walk import random_walk_pe
from glem_l import TorchScriptNetwork
from glem_l.cli import main


class DummyPreparator:
    @staticmethod
    def collate(items):
        counts = torch.tensor(items, dtype=torch.long)
        info = MolBatchInfo(counts, torch.ones_like(counts), [str(n) for n in items],
                            [["C"] for _ in items], [[[0]] for _ in items])
        return SimpleNamespace(flat_inputs={"counts": counts}, info=info)


class DummyNetwork:
    input_names = ("counts",)
    device = "cpu"

    def __init__(self):
        self.pair_refs = []
        self.retained_before_call = []
        self.peak_pairs = 0

    def __call__(self, counts):
        self.retained_before_call.append(sum(ref() is not None for ref in self.pair_refs))
        batch, atoms = len(counts), int(counts.max())
        mask = torch.arange(atoms).unsqueeze(0) < counts.unsqueeze(1)
        values = torch.arange(atoms, dtype=torch.float32).view(1, atoms, 1) + 1
        single = values.expand(batch, atoms, 512).clone()
        pair = torch.ones(batch, atoms, atoms, 256, dtype=torch.float32)
        frag_pair = torch.ones(batch, 1, 1, 256, dtype=torch.float32)
        self.pair_refs.extend([weakref.ref(pair), weakref.ref(frag_pair)])
        self.peak_pairs = max(self.peak_pairs, sum(ref() is not None for ref in self.pair_refs))
        return {
            "emb_atom_single": single,
            "emb_atom_pair": pair,
            "emb_frag_single": torch.ones(batch, 1, 512, dtype=torch.float32),
            "emb_frag_pair": frag_pair,
            "emb_rep": counts.to(torch.float32).view(batch, 1).expand(batch, 512).clone(),
            "atom_node_mask": mask,
            "atom_edge_mask": mask[:, :, None] & mask[:, None, :],
            "frag_node_mask": torch.ones(batch, 1, dtype=torch.bool),
            "frag_edge_mask": torch.ones(batch, 1, 1, dtype=torch.bool),
        }


def dummy_frontend():
    frontend = object.__new__(GlemFrontend)
    frontend.preparator = DummyPreparator()
    return frontend


class RuntimeTests(unittest.TestCase):
    def test_molecule_chunks_release_pair_outputs(self):
        frontend = dummy_frontend()
        for chunks in (2, 24):
            for pooling in (None, "mean", "sum"):
                with self.subTest(chunks=chunks, pooling=pooling):
                    counts = [1, 3, 2] * chunks
                    network = DummyNetwork()
                    with patch("glem_frontend.pipeline.merge_outputs", side_effect=AssertionError("unused outputs merged")):
                        result = frontend.embed_prepared(counts, network, pooling=pooling, molecules_per_call=3)
                    expected = frontend.embed_prepared(counts, DummyNetwork(), pooling=pooling)
                    torch.testing.assert_close(result.mol, expected.mol)
                    self.assertIsNone(result.atom)
                    self.assertIsNone(result.frag)
                    self.assertEqual(network.peak_pairs, 2)
                    self.assertEqual(network.retained_before_call, [0] * chunks)
                    self.assertTrue(all(ref() is None for ref in network.pair_refs))

    def test_full_output_views_preserve_shapes_and_valid_values(self):
        frontend = dummy_frontend()
        counts = [1, 3, 2, 1]
        full = frontend.embed_prepared(counts, DummyNetwork(), return_as="raw")
        for mode in ("raw", "hierarchical", "atom", "frag"):
            with self.subTest(mode=mode):
                result = frontend.embed_prepared(counts, DummyNetwork(), return_as=mode, molecules_per_call=2)
                if mode == "raw":
                    self.assertIsInstance(result, LigandForwardOutput)
                    torch.testing.assert_close(result.emb_rep, full.emb_rep)
                    torch.testing.assert_close(result.emb_atom_pair[result.atom_e_mask], full.emb_atom_pair[full.atom_e_mask])
                    self.assertEqual(result.batch_metadata.atom_counts.tolist(), counts)
                    self.assertTrue(torch.all(result.emb_atom_pair[~result.atom_e_mask] == 0))
                else:
                    expected = select_return(full, mode)
                    torch.testing.assert_close(result.mol, expected.mol)
                    if result.atom is not None:
                        torch.testing.assert_close(result.atom[result.atom_mask], expected.atom[expected.atom_mask])
                    if result.frag is not None:
                        torch.testing.assert_close(result.frag, expected.frag)

    def test_invalid_batch_and_empty_inputs(self):
        for items, batch_size in (([1], 0), ([], 1)):
            with self.assertRaises(ValueError):
                dummy_frontend().embed_prepared(items, DummyNetwork(), molecules_per_call=batch_size)

    def test_random_walk_ignores_global_float_dtype(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            result = random_walk_pe(torch.tensor([[0, 1], [1, 0]]), 2, 3)
            self.assertEqual(result.dtype, torch.float32)
            torch.testing.assert_close(result, torch.tensor([[0, 1, 0], [0, 1, 0]], dtype=torch.float32))
        finally:
            torch.set_default_dtype(previous)

    def test_network_disables_gradients_and_autocast(self):
        def module(tensor):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            return tensor + 1
        network = TorchScriptNetwork(module, ("x",), torch.device("cpu"))
        with torch.autocast("cpu"):
            self.assertEqual(network(torch.ones(1)).dtype, torch.float32)
        with self.assertRaisesRegex(ValueError, "float32"):
            network(torch.ones(1, dtype=torch.float64))

    def test_mol_preconditions_and_stereo_preservation(self):
        preparator = object.__new__(InputPreparator)
        preparator.conformer_seed = 42
        with self.assertRaisesRegex(ValueError, "explicit hydrogen"):
            preparator._normalize_to_mols(Chem.AddHs(Chem.MolFromSmiles("CCO")), "mol")
        for smiles in ("CCO", "C[C@H](O)F", "CC(O)F"):
            original = Chem.MolFromSmiles(smiles)
            Chem.AssignStereochemistry(original, cleanIt=True, force=True)
            normalized = preparator._normalize_to_mols(original, "mol")[0]
            self.assertEqual(Chem.MolToSmiles(original), Chem.MolToSmiles(normalized))
            self.assertEqual([a.GetChiralTag() for a in original.GetAtoms()], [a.GetChiralTag() for a in normalized.GetAtoms()])
            self.assertEqual(original.GetNumConformers(), 0)
            self.assertEqual(normalized.GetNumConformers(), 1)

    def test_cli_chunk_size_and_safe_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "embeddings.npy"
            with patch("glem_l.cli.load_embedder") as loader, patch("sys.stdout", new_callable=io.StringIO):
                embedder = loader.return_value
                embedder.embed_smiles.return_value = LigandEmbedding(torch.ones(2, 512))
                self.assertEqual(main(["--smiles", "CCO", "C", "--output", str(output), "--batch-size", "1"]), 0)
                embedder.embed_smiles.assert_called_once_with(["CCO", "C"], return_as="mol", molecules_per_call=1)
                array = np.load(output, allow_pickle=False)
                self.assertEqual(array.shape, (2, 512))
                self.assertEqual(array.dtype, np.float32)
                loader.reset_mock()
                with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                    main(["--smiles", "C", "--output", str(output)])
                loader.assert_not_called()
                self.assertEqual(main(["--smiles", "CCO", "C", "--output", str(output), "--overwrite"]), 0)

    def test_cli_rejects_empty_and_conflicting_inputs(self):
        for args in (["--smiles", ""], ["--smiles"], ["--smiles", "C", "--sdf", "x.sdf"], ["--smiles", "C", "--batch-size", "0"]):
            with self.subTest(args=args), patch("sys.stderr", new_callable=io.StringIO), patch("glem_l.cli.load_embedder") as loader:
                with self.assertRaises(SystemExit):
                    main([*args, "--output", "unused.npy"])
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
