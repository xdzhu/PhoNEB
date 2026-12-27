# An Al vacancy hop with VASP or ABACUS

Use the same Python workflow for both calculators. The example constructs a
2 × 2 × 2 conventional fcc Al supercell with a lattice parameter of 4.05 Å,
removes the atom at the origin and moves its neighbor at fractional
(0.75, 0.75, 0) into the vacancy. The two structures keep the same atom
order. The nearest periodic image of the target is (1, 1, 0).

## Preview the path

Install PhoNEB 0.2.0 or later. Download this folder from
[GitHub](https://github.com/xdzhu/PhoNEB/tree/main/examples/al_vacancy)
or use the source distribution. Run the following commands from this folder.

```bash
python vasp_neb.py
python abacus_neb.py
```

Both print `7 images, 31 atoms, longest hop 2.863782 Angstrom`. This
checks the ideal geometry without creating files or launching a calculator.
The longest hop is 4.05/√2 Å. The default `mic=True` crosses two periodic
boundaries. With `mic=False` this particular input would move the atom
three times as far in the opposite direction.

## Run one backend

The commands below are examples for a Linux allocation. Use one Python
process. Set `--command` to the launcher for **one** static calculation on
your machine. The script visits the images in sequence. Check a single SCF
energy, force and stress calculation in your environment first. Use a fresh
`--workdir` for each run. Execution can require many SCF calculations.

### VASP

You need a licensed VASP installation and an Al PBE PAW dataset. The ASE
VASP writer looks up the element under `VASP_PP_PATH`. These commands
assume the unversioned layout shown in the
[ASE VASP setup](https://docs.ase-lib.org/ase/calculators/vasp.html).
Copy the same dataset into a private input directory. Keep it outside
version control. PhoNEB checks and uses that exact file in every image.

```bash
export VASP_PP_PATH=/path/to/your/vasp/potentials
inputs="$HOME/phoneb-al-inputs"
mkdir "$inputs"
cp vasp/INCAR vasp/KPOINTS "$inputs/"
cp "$VASP_PP_PATH/potpaw_PBE/Al/POTCAR" "$inputs/"
python vasp_neb.py --execute --inputs "$inputs" \
    --command "srun -n 8 vasp_std" --workdir "$HOME/Al-vasp-01"
```

Set the cutoff (400 eV) and electronic convergence (10⁻⁷ eV) in
[vasp_neb.py](vasp_neb.py). These Python parameters override the source
[INCAR](vasp/INCAR). The example uses PBE, Gaussian smearing of 0.10 eV
and a Γ-centered 4 × 4 × 4 mesh in [KPOINTS](vasp/KPOINTS).
VASP returns static energies, forces and stress with `IBRION=-1`, `NSW=0`,
`ISIF=2` and `ISYM=-1`. PhoNEB and ASE update the coordinates. Do not
change any source input during a run.

### ABACUS

You need an ABACUS executable, a PBE Al UPF pseudopotential and an ASE
build with the ABACUS calculator and I/O adapter. See the
[ase-abacus version used to check input writing](https://github.com/ieiue/ase-abacus/tree/10de35e96dc0ba79425a9645fb394653e8fa17c2).
Standard ASE wheels may lack these modules. The adapter must support
`AbacusProfile(command)` with a command string and the `Abacus` calculator's
`pp`, `pseudo_dir`, `basis` and `kpts` options. Check the Python environment
that will run the band.

```bash
python -c 'from ase.calculators.abacus import Abacus, AbacusProfile; import ase.io.abacus'
phoneb doctor --backend abacus
python abacus_neb.py --execute --pseudo /path/to/Al.upf \
    --command "mpirun -np 8 abacus" --workdir "$HOME/Al-abacus-01"
```

[abacus_neb.py](abacus_neb.py) specifies a plane-wave PBE calculation with
an 80 Ry cutoff, Gaussian smearing of 0.01 Ry, a 4 × 4 × 4 mesh and
`scf_thr=1e-8`. The explicit empty `basis={}` prevents the adapter from
looking up localized orbitals or `ABACUS_ORBITAL_PATH` for plane waves.
Each calculator receives the absolute pseudopotential directory. PhoNEB
requests forces, stress and a structure from every static calculation.

## Read the result

[al_vacancy.py](al_vacancy.py) first relaxes the endpoints separately with
ASE FIRE at fixed cell to 0.01 eV/Å. It interpolates seven images, checks a
minimum distance of 1.8 Å and runs climbing-image NEB with five moving
images to 0.03 eV/Å. Each step is limited to 0.05 Å. The endpoint limit is
200 steps and the band limit is 300. A failure to converge raises an error.

| Output under `--workdir` | Contents |
|---|---|
| `endpoint_0/relaxed.traj`, `endpoint_1/relaxed.traj` | Relaxed endpoints and their separate SCF directories |
| `initial.traj` | Short periodic path before NEB |
| `band/image_0000` … `band/image_0006` | Independent static calculator files |
| `band/phoneb.opt.log`, `band/phoneb.traj` | Optimizer progress and trajectory |
| `final.traj` | Last evaluated chain with stored energies and forces |

After successful completion, change into the work directory and read the
profile without starting another calculation.

```python
from ase.io import read

images = read("final.traj", ":")
energies = [image.get_potential_energy() for image in images]
print("Relative energies (eV)", [e - energies[0] for e in energies])
print("Forward barrier (eV)", max(energies) - energies[0])
```

Inspect the relaxed endpoints, path and climbing image. These settings
illustrate a calculation. Converge the cell size, lattice parameter, cutoff,
mesh, smearing, image count and tolerances for the chosen dataset before
reporting a barrier. The example tests use ASE EMT to exercise the workflow
offline. They provide no VASP or ABACUS reference barrier.
