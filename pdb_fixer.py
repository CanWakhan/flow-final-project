"""Starting structure from a deposited PDB file, with PDBFixer (report §2.2).

Removes heterogens, crystallographic water included, replaces non-standard
residues and adds missing heavy atoms and hydrogens (pH 7.0); unresolved
residues are not modelled. Keeps an NMR file's first model and the deposited
residue numbers. Writes <system>_start.pdb.
"""
from pdbfixer import PDBFixer
from openmm.app import PDBFile
import sys

if len(sys.argv) != 3:
    sys.exit(f"usage: {sys.argv[0]} <input_stem> <system>, e.g. 2RJY villin "
             f"(writes villin_start.pdb)")
INPUT, OUTPUT = sys.argv[1], sys.argv[2]

fixer = PDBFixer(filename=f'{INPUT}.pdb')

print([r.id for r in fixer.topology.residues()][:5])   # the first residue numbers
fixer.findMissingResidues()
fixer.missingResidues = {}              # unresolved residues are not modelled
fixer.findNonstandardResidues()
fixer.replaceNonstandardResidues()
fixer.removeHeterogens(keepWater=False)
fixer.findMissingAtoms()
fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.0)
with open(f'{OUTPUT}_start.pdb', 'w') as fh:
    PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
