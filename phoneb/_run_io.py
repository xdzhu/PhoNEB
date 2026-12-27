"""Read and persist complete NEB chains and recovery information."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ase import Atoms
from ase.io.trajectory import Trajectory

from ._geometry import _validate_chain_compatibility


def read_chain_trajectory(
    path: str | Path,
    *,
    n_images: int,
    step: int = -1,
) -> list[Atoms]:
    """Read one complete VC-NEB chain from a flat ASE trajectory.

    ``run_vcneb`` stores each optimizer snapshot as ``n_images`` consecutive
    trajectory frames.  Interrupted writes can leave a partial tail; negative
    steps count over complete snapshots only, so ``step=-1`` returns the latest
    complete chain and ignores any partial trailing frames.
    """

    if n_images < 2:
        raise ValueError("n_images must include endpoints and be at least 2")
    frames = list(Trajectory(str(path), "r"))
    complete_steps = len(frames) // n_images
    if complete_steps == 0:
        raise ValueError(f"No complete {n_images}-image chain found in {path}")
    step_index = complete_steps + step if step < 0 else step
    if step_index < 0 or step_index >= complete_steps:
        raise IndexError(f"Trajectory {path} has {complete_steps} complete chain snapshots; got step {step}")
    chain = [frame.copy() for frame in frames[step_index * n_images : (step_index + 1) * n_images]]
    _validate_chain_compatibility(chain)
    return chain


def apply_chain_state(target: Sequence[Atoms], source: Sequence[Atoms]) -> None:
    """Copy cells and positions from ``source`` images while preserving calculators."""

    if len(target) != len(source):
        raise ValueError(f"Expected {len(target)} source images, got {len(source)}")
    _validate_chain_compatibility(source)
    target_symbols = target[0].get_chemical_symbols()
    for image_index, (dst, src) in enumerate(zip(target, source)):
        if dst.get_chemical_symbols() != target_symbols or src.get_chemical_symbols() != target_symbols:
            raise ValueError(f"Image {image_index} atom symbols/order are incompatible with the target chain")
        dst.set_cell(src.cell.array, scale_atoms=False)
        dst.set_positions(src.positions)
        dst.pbc = src.pbc
