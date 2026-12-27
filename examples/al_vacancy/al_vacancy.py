"""One Al atom hops to the adjacent vacancy across two periodic boundaries."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import write
from ase.optimize import FIRE

import phoneb as ph


def endpoints():
    initial = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 2))
    vacancy = initial.pop(0).position
    final = initial.copy()
    # Keep the atom order so the moving atom keeps its identity.
    offset = initial.get_scaled_positions() - [0.75, 0.75, 0.0]
    mover = np.linalg.norm(offset, axis=1).argmin()
    final.positions[mover] = vacancy
    return initial, final


def path(initial, final):
    # Seven images including the endpoints. MIC takes the short periodic hop.
    return ph.interpolate(initial, final, 7, minimum_distance=1.8)


def options(backend):
    parser = ArgumentParser(description=f"Al vacancy CI-NEB with {backend}")
    parser.add_argument("--execute", action="store_true",
                        help="relax the endpoints and band (default: preview geometry only)")
    parser.add_argument("--command", help="launcher and executable for one SCF calculation")
    parser.add_argument("--workdir", type=Path, default=Path(f"Al-{backend}"),
                        help="new directory for this run")
    return parser


def preview():
    images = path(*endpoints())
    hops = images[-1].positions - images[0].positions
    print(f"{len(images)} images, {len(images[0])} atoms, "
          f"longest hop {np.linalg.norm(hops, axis=1).max():.6f} Angstrom")
    print("Geometry preview only. Use --execute to run the calculations.")


def run(calculator, workdir):
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    initial, final = endpoints()
    for index, atoms in enumerate((initial, final)):
        directory = workdir / f"endpoint_{index}"
        directory.mkdir()
        atoms.calc = calculator(index, atoms, directory)
        opt = FIRE(atoms, maxstep=0.05, logfile=directory / "fire.log")
        if not opt.run(fmax=0.01, steps=200):
            raise RuntimeError(f"Endpoint {index} did not converge. See {directory}")
        write(directory / "relaxed.traj", atoms)

    images = path(initial, final)
    write(workdir / "initial.traj", images)
    result = ph.relax(
        images, cell="fixed", calculator=calculator, workdir=workdir / "band",
        climb=True, fmax=0.03, steps=300, maxstep=0.05,
    )
    write(workdir / "final.traj", result.images)
    print(result.summary())
    if not result.converged:
        raise RuntimeError("The band did not converge. Inspect band/phoneb.opt.log.")
    return result
