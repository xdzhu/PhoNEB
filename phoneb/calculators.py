"""Image factories share the signature (image_index, atoms, directory).

Use attach for file-backed images. For in-memory relax and release, supply
a factory that accepts None as its directory argument.
"""
from .backends import (attach_image_calculators as attach, backend_specs as specs,
                       make_ase_calculator_factory as factory,
                       make_ase_abinit_factory as abinit, make_ase_cp2k_factory as cp2k,
                       make_ase_lammps_factory as lammps)
from .calculator import validate_image_calculators as validate
from .abacus import make_ase_abacus_factory as abacus
from .vasp import make_ase_vasp_factory as vasp
from .qe import make_ase_espresso_factory as qe

__all__ = ["attach", "specs", "factory", "validate", "abacus", "vasp", "qe", "cp2k",
           "abinit", "lammps"]
