"""RDKit helpers: SMILES parsing and conformer generation."""

from __future__ import annotations

import logging

from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


def smi2mol(
    smiles: str,
    kekuilze: bool = False,
    sanitize: bool = True,
) -> Chem.Mol:
    """Parse a SMILES string; raise ValueError when RDKit rejects it."""
    m = Chem.MolFromSmiles(smiles, sanitize=sanitize)
    if m is None:
        raise ValueError(f"Fail to convert smiles ({smiles}) to RDKit Mol.")
    if kekuilze:
        Chem.Kekulize(m)
    return m


def generate_conformer(
    mol: Chem.Mol,
    max_attempts: int = 5,
    optimize_iters: int = 500,
    ignore_failures: bool = True,
) -> Chem.Mol:
    """Generate one unseeded ETKDGv3 + MMFF94s conformer.

    Returns a copy without hydrogens and with stereochemistry assigned from
    3-D. With ignore_failures=True a failure returns a copy of the input.
    """
    orig_m = Chem.Mol(mol)

    try:
        new_m = Chem.Mol(mol)
        new_m.RemoveAllConformers()
        new_m = Chem.AddHs(new_m)

        params = AllChem.ETKDGv3()
        params.maxAttempts = max_attempts
        success = False

        if AllChem.EmbedMolecule(new_m, params) == 0:
            success = True

        if not success:
            logger.warning(
                "Initial embedding failed, retrying with random coordinates."
            )
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(new_m, params) != 0:
                raise ValueError(
                    "Conformer embedding failed after randomization."
                )

        opt_status = AllChem.MMFFOptimizeMolecule(
            new_m,
            confId=0,
            mmffVariant="MMFF94s",
            maxIters=optimize_iters,
        )
        if opt_status != 0:
            logger.warning("MMFF optimization returned status %s.", opt_status)

        result = Chem.RemoveHs(new_m)
        Chem.rdmolops.AssignStereochemistryFrom3D(result)
        return result

    except Exception:
        if ignore_failures:
            logger.exception(
                "Generating conformer failed. Use the original conformer."
            )
            return orig_m

        raise


def generate_conformer_seeded(
    mol: Chem.Mol, conformer_seed: int | None = None
) -> Chem.Mol:
    """Generate one ETKDGv3 + MMFF94s conformer, optionally seeded.

    conformer_seed=None draws from RDKit's process-global random stream, so
    the conformer then depends on what was embedded before. Raises ValueError
    when embedding fails even with random coordinates.
    """
    if conformer_seed is None:
        return generate_conformer(mol, ignore_failures=False)

    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    work = Chem.AddHs(work)

    params = AllChem.ETKDGv3()
    params.maxIterations = 5
    params.randomSeed = int(conformer_seed)
    if AllChem.EmbedMolecule(work, params) != 0:
        logger.warning(
            "Initial embedding failed, retrying with random coordinates."
        )
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(work, params) != 0:
            raise ValueError("Conformer embedding failed after randomization.")

    status = AllChem.MMFFOptimizeMolecule(
        work, confId=0, mmffVariant="MMFF94s", maxIters=500
    )
    if status != 0:
        logger.warning("MMFF optimization returned status %s.", status)

    result = Chem.RemoveHs(work)
    Chem.rdmolops.AssignStereochemistryFrom3D(result)
    return result
