"""Command-line molecule embeddings (GLEM-L or GLEM-X) saved as a numeric NumPy array."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import load_embedder


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("batch size must be at least 1")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glem-embed", description=__doc__)
    parser.add_argument("--model", choices=("glem-l", "glem-x"), default="glem-l", help="Model (default: glem-l)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", nargs="+", help="SMILES strings in output order")
    source.add_argument("--sdf", nargs="+", type=Path, help="Structure files; all readable records")
    source.add_argument("--cif", type=Path, help="GLEM-X only: mmCIF file holding the target ligand or its context")
    target = parser.add_argument_group("GLEM-X target selection (with --cif)")
    target.add_argument("--chain", help="label_asym_id of the target ligand inside the mmCIF file")
    target.add_argument("--comp-id", help="CCD id of the target ligand, shown in error messages")
    target.add_argument("--target-sdf", type=Path, help="Target ligand placed in the frame of an mmCIF file without it")
    target.add_argument("--cutoff", type=float, default=7.0, help="Context distance cutoff in Angstrom (default: 7.0)")
    target.add_argument("--max-context", type=_positive_int, default=48, help="Most context molecules kept (default: 48)")
    parser.add_argument("--output", required=True, type=Path, help="Destination .npy file")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N (default: cpu)")
    parser.add_argument("--batch-size", type=_positive_int, default=8,
                        help="Molecules (GLEM-L) or complexes (GLEM-X) per network call (default: 8)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
    return parser


def _check(parser: argparse.ArgumentParser, args) -> None:
    if args.smiles is not None and any(not s.strip() for s in args.smiles):
        parser.error("SMILES input must not be empty")
    if args.cif is not None and args.model != "glem-x":
        parser.error("--cif requires --model glem-x")
    if args.cif is None and any(v is not None for v in (args.chain, args.comp_id, args.target_sdf)):
        parser.error("--chain, --comp-id and --target-sdf require --cif")
    if args.cif is not None and (args.chain is None) == (args.target_sdf is None):
        parser.error("--cif needs exactly one of --chain (target inside the file) or --target-sdf")
    if args.target_sdf is not None and args.comp_id is not None:
        parser.error("--comp-id applies to --chain only")
    if args.output.suffix.lower() != ".npy":
        parser.error("--output must name a .npy file")
    if args.output.exists() and not args.overwrite:
        parser.error("output already exists; pass --overwrite to replace it")
    if not args.output.parent.is_dir():
        parser.error("output parent directory does not exist")


def _embed_glem_l(args):
    embedder = load_embedder(device=args.device, conformer_seed=42)
    method, inputs = (embedder.embed_smiles, args.smiles) if args.smiles is not None else (embedder.embed_sdf, args.sdf)
    return method(inputs, return_as="mol", molecules_per_call=args.batch_size).mol


def _embed_glem_x(args):
    from glem_x import load_glemx

    glemx = load_glemx(device=args.device, conformer_seed=42)
    if args.smiles is not None:
        return glemx.embed_smiles(args.smiles, return_as="mol", complexes_per_call=args.batch_size).mol
    if args.sdf is not None:
        return glemx.embed_sdf(args.sdf, return_as="mol", complexes_per_call=args.batch_size).mol
    if args.target_sdf is not None:
        return glemx.embed_structure(args.cif, args.target_sdf, return_as="mol",
                                     threshold_dist=args.cutoff, max_context=args.max_context).mol
    return glemx.embed_cif(args.cif, args.chain, target_comp_id=args.comp_id, return_as="mol",
                           threshold_dist=args.cutoff, max_context=args.max_context).mol


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _check(parser, args)
    try:
        vectors = _embed_glem_x(args) if args.model == "glem-x" else _embed_glem_l(args)
        array = vectors.detach().cpu().numpy().astype(np.float32, copy=False)
        with args.output.open("wb" if args.overwrite else "xb") as stream:
            np.save(stream, array, allow_pickle=False)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"glem-embed: {exc}\n")
    print(f"Saved {array.shape[0]} molecule vectors with shape {array.shape} to {args.output}")
    return 0
