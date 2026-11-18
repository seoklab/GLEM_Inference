"""Descriptor name -> RDKit function, for the molecule-level descriptor tensor."""

from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import (
    CalcAsphericity,
    CalcExactMolWt,
    CalcNumAliphaticRings,
    CalcNumAmideBonds,
    CalcNumAromaticRings,
    CalcNumAtomStereoCenters,
    CalcNumHBA,
    CalcNumHBD,
    CalcNumHeavyAtoms,
    CalcNumHeteroatoms,
    CalcNumHeterocycles,
    CalcNumRotatableBonds,
    CalcPBF,
    CalcRadiusOfGyration,
    CalcTPSA,
)

PROPS2FUNC = {
    "asphericity": CalcAsphericity,
    "molwt": CalcExactMolWt,
    "numAliRings": CalcNumAliphaticRings,
    "numAmideBonds": CalcNumAmideBonds,
    "numAroRings": CalcNumAromaticRings,
    "numAtomStereocenters": CalcNumAtomStereoCenters,
    "numHBA": CalcNumHBA,
    "numHBD": CalcNumHBD,
    "numHeavyAtoms": CalcNumHeavyAtoms,
    "numHeteroatoms": CalcNumHeteroatoms,
    "numHeterocycles": CalcNumHeterocycles,
    "numRotBonds": CalcNumRotatableBonds,
    "pbf": CalcPBF,
    "rog": CalcRadiusOfGyration,
    "TPSA": CalcTPSA,
    "logP": Descriptors.MolLogP,
}
