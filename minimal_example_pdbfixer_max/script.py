from openmm.app import PDBFile as openmm_PDB, ForceField
from openmm import NonbondedForce
from pdbfixer import PDBFixer


fixer = PDBFixer(filename="2PWS.cif")
fixer.missingResidues = {}
fixer.findMissingAtoms()
for residue, missing_atoms in fixer.missingAtoms.items():
   print(f"Atom(s) {' '.join(atom.name for atom in missing_atoms)} were added by PDBFixer.")
fixer.addMissingAtoms()
openmm_PDB.writeFile(fixer.topology, fixer.positions, open(f"repaired.pdb", 'w'), keepIds=True)
