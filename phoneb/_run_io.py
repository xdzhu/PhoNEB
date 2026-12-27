"""Read and persist complete NEB chains and recovery information."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

from ase import Atoms
from ase.io import write
from ase.io.trajectory import Trajectory

from ._geometry import _validate_chain_compatibility
from .calculator import classify_calculator_failure
from .step_control import CandidateStepRejected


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
    complete chain and ignores any partial trailing frames. Copies omit
    calculator results so that a new run can attach fresh calculators.
    """
    return _read_snapshot(path, n_images, step, keep_results=False)


def read_chain_with_results(
    path: str | Path,
    *,
    n_images: int,
    step: int = -1,
) -> list[Atoms]:
    """Read a complete chain for analysis, preserving stored ASE single points.

    Count both endpoints in n_images. Negative steps count from the last
    complete chain. Missing results are never computed or filled in. Stored
    energies, forces and stresses only apply to the saved structures.
    """
    return _read_snapshot(path, n_images, step, keep_results=True)


def _read_snapshot(path, n_images, step, *, keep_results):
    if n_images < 2:
        raise ValueError("n_images must include endpoints and be at least 2")
    with Trajectory(str(path), "r") as trajectory:
        # Recovery historically decodes the entire file, including the tail.
        # Analysis only needs to decode the requested complete chain.
        frames = trajectory if keep_results else list(trajectory)
        complete_steps = len(frames) // n_images
        if complete_steps == 0:
            raise ValueError(f"No complete {n_images}-image chain found in {path}")
        index = complete_steps + step if step < 0 else step
        if not 0 <= index < complete_steps:
            raise IndexError(f"Trajectory {path} has {complete_steps} complete chain snapshots; got step {step}")
        start = index * n_images
        snapshot = frames[start:start + n_images]
        chain = list(snapshot) if keep_results else [frame.copy() for frame in snapshot]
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


def _write_snapshot_file(path: Path, images, **options) -> None:
    """Publish one complete ASE file, even if writing the next file fails."""
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        write(temporary, images, **options)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_step_directory(directory, step, images):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    _write_snapshot_file(root / f"chain_step_{step:04d}.traj", images, format="traj")
    step_dir = root / f"step_{step:04d}"
    step_dir.mkdir(exist_ok=True)
    for index, image in enumerate(images):
        _write_snapshot_file(step_dir / f"POSCAR_{index:02d}", image, format="vasp", direct=True, vasp5=True)


def _next_snapshot_step(directory: str | Path) -> int:
    root = Path(directory)
    if not root.exists():
        return 0
    next_step = 0
    for path in root.iterdir():
        name = path.name
        if name.startswith("chain_step_") and name.endswith(".traj"):
            token = name.removeprefix("chain_step_").removesuffix(".traj")
        elif name.startswith("step_"):
            token = name.removeprefix("step_")
        else:
            continue
        try:
            next_step = max(next_step, int(token) + 1)
        except ValueError:
            continue
    return next_step


def _write_json_atomic(path: str | Path, payload: Mapping[str, object]) -> None:
    """Persist a small machine-readable report without exposing partial JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _calculator_diagnostic_paths(images: Sequence[Atoms]) -> list[Path]:
    """Return existing tails worth reading when an external calculator fails."""

    relative_names = (
        Path("OUT.ABACUS") / "running_scf.log",
        Path("running_scf.log"),
        Path("OUTCAR"),
        Path("vasp.out"),
        Path("vasp.err"),
        Path("stdout"),
        Path("stderr"),
    )
    paths: list[Path] = []
    seen: set[Path] = set()
    for image in images:
        directory = getattr(getattr(image, "calc", None), "directory", None)
        if directory is None:
            continue
        root = Path(directory)
        for relative in relative_names:
            path = root / relative
            if path.is_file() and path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


class RunOutput:
    """One trajectory and one snapshot counter across ASE optimizer restarts."""

    def __init__(self, band, *, trajectory, trajectory_mode, snapshot_dir, snapshot_start):
        if trajectory_mode not in {"w", "a"}:
            raise ValueError("trajectory_mode must be 'w' or 'a'")
        self.band = band
        self.trajectory = trajectory
        self.snapshot_dir = snapshot_dir
        self.writer = Trajectory(str(trajectory), trajectory_mode) if trajectory else None
        try:
            if snapshot_start is None:
                append = trajectory_mode == "a" and snapshot_dir is not None
                snapshot_start = _next_snapshot_step(snapshot_dir) if append else 0
            if snapshot_start < 0:
                raise ValueError("snapshot_start must be non-negative")
            self.next_step = int(snapshot_start)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.writer is not None:
            self.writer.close()

    def save(self):
        snapshots = self.band.evaluated_snapshot_images()
        if self.writer is not None:
            for image in snapshots:
                self.writer.write(image)
        if self.snapshot_dir is not None:
            self.band.write_step_directory(self.snapshot_dir, self.next_step)
        self.next_step += 1

    def write_failure(self, path, error, *, name, optimizer, candidate_retries,
                      line_search_retries, retry_history):
        """Record the current optimizer state without masking the original failure."""
        diagnostic_paths = _calculator_diagnostic_paths(self.band.images)
        if isinstance(error, CandidateStepRejected):
            category, details = "candidate_step_rejected", error.details
        else:
            category = classify_calculator_failure(error, diagnostic_paths=diagnostic_paths)
            details = []
        payload = {
            "status": "failed",
            "error_type": type(error).__name__,
            "failure_category": category,
            "error": str(error),
            "optimizer": name,
            "optimizer_steps_completed": int(getattr(optimizer, "nsteps", 0)),
            "candidate_step_retries_allowed": candidate_retries,
            "candidate_step_history": getattr(optimizer, "candidate_step_history", []),
            "candidate_rejection_details": details,
            "line_search_retries_allowed": line_search_retries,
            "line_search_retries_used": len(retry_history),
            "line_search_retry_history": retry_history,
            # 0.1 records the next absolute index, including any prior snapshots.
            "snapshot_steps_written": self.next_step,
            "n_images": len(self.band.images),
            "trajectory": str(self.trajectory) if self.trajectory is not None else None,
            "snapshot_dir": str(self.snapshot_dir) if self.snapshot_dir is not None else None,
            "diagnostic_paths": [str(path) for path in diagnostic_paths],
            "recovery_hint": (
                "Inspect the preserved trajectory/snapshots, correct the calculator or "
                "optimizer settings, then resume from the latest complete chain snapshot."
            ),
        }
        try:
            _write_json_atomic(path, payload)
        except Exception:
            # An optional report must never replace a calculator/optimizer error.
            pass
