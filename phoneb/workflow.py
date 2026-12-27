"""Ordinary and staged optimizations using the same image factories."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
from numbers import Real
from pathlib import Path

import numpy as np

from . import optimizer_registry
from .backends import _attach as attach
from .band import CellBoundary as CellBoundary, PhoNEB
from .config import PreparedRun, check_fresh_run, resolve_climb
from .phonons import prepare_stages


@dataclass
class Result:
    """Energies in eV per simulation cell. Stages are ordered by execution."""
    images: list
    barrier_eV: float
    reaction_eV: float
    converged: bool
    climb_active: bool
    boundary: dict
    band: object = None
    optimizer: object = None
    stages: tuple = ()
    bands: tuple = ()

    @classmethod
    def from_stages(cls, rows, bands):
        """Present the last stage as the final band, retaining the full series."""
        last = rows[-1]
        boundary = {k: last[k] for k in ("cell", "fixed_axes", "allow_tilt", "cell_rank")}
        start, end = last["endpoints_eV"]
        return cls(bands[-1], last["forward_eV"], end - start,
                   last["converged"], last["climb_active"], boundary,
                   stages=tuple(rows), bands=tuple(bands))

    def summary(self) -> str:
        """Format stored results only. Energies are per simulation cell."""
        status = "converged" if self.converged else "not converged"
        ci = "active" if self.climb_active else "inactive"
        lines = [
            f"PhoNEB {status} | CI {ci} | eV per cell",
            f"Forward {self.barrier_eV:.6f} | Reverse {self.reverse_eV:.6f}",
        ]
        if self.stages:
            lines.append("Stage  Modes       Internal rank  Cell rank  Endpoint added    Forward       Drop")
            for i, row in enumerate(self.stages):
                modes = "all" if row["selected"] is None else str(row["selected"])
                drop = row["drop_eV"]
                change = "--" if drop is None else f"{drop:+.6f}"
                lines.append(
                    f"{i:>5}  {modes:<10}  {row['internal_rank']:>12}  {row['cell_rank']:>9}  "
                    f"{str(row['endpoint_completed']):>14}  {row['forward_eV']:>9.6f}  {change:>9}"
                )
        return "\n".join(lines)

    @property
    def reverse_eV(self):
        return self.barrier_eV - self.reaction_eV


def _solve(run, *, fmax, climb, use_optimizer_energies=False, **options):
    """Evaluate the final forces once and apply the same CI gate in both interfaces."""
    from .core import run_vcneb

    band, optimizer = run_vcneb(run.images, fmax=fmax, climb=climb, **options)
    # Preserve 0.1's evaluation order for stateful calculators. The CLI reports
    # the last optimizer energies, Python reports the final force evaluation.
    energies = band.barrier() if use_optimizer_energies else None
    gradient = -band.get_forces()
    reached = band.converged(gradient, fmax)
    forward, reaction = energies if energies is not None else band.barrier()
    result = Result(
        band.evaluated_snapshot_images(), forward, reaction,
        reached and (not climb or band.climb), bool(band.climb),
        run.boundary_record, band, optimizer,
    )
    return result, reached, band.gradient_norm(gradient)


def _prepare_optimizer(options):
    """Check the optimizer before a file-backed calculator can start a process."""
    if "optimizer" in options:
        optimizer_registry.get_optimizer_spec(options["optimizer"])
    if "maxstep" not in options:
        return

    step = options.pop("maxstep")
    if isinstance(step, bool) or not isinstance(step, Real):
        raise ValueError("maxstep must be a real number")
    try:
        step = float(step)
    except OverflowError as exc:
        raise ValueError("maxstep exceeds the floating-point range") from exc
    if not 0 < step < np.inf:
        raise ValueError("maxstep must be finite and positive")
    supplied = options.get("optimizer_kwargs")
    kwargs = {} if supplied is None else dict(supplied)
    if "maxstep" in kwargs:
        raise ValueError("supply maxstep either directly or in optimizer_kwargs, not both")
    kwargs["maxstep"] = step
    options["optimizer_kwargs"] = kwargs


def _calculator_factory(calculator, calculator_factory):
    """Accept the original keyword without ever sharing a calculator instance."""
    if calculator is not None and calculator_factory is not None:
        raise TypeError("pass either calculator or calculator_factory, not both")
    factory = calculator if calculator is not None else calculator_factory
    if factory is not None and not callable(factory):
        raise TypeError("calculator must be a factory(index, atoms, directory)")
    return factory


def relax(images, *, cell, fixed_axes=None, allow_tilt=False, pressure_gpa=0.,
          calculator=None, calculator_factory=None, workdir=None, climb=None, climb_after=None,
          reference=None, modes=None, selected=None, complete_endpoint=False,
          degeneracy_cm1=0.1, fmax=0.10, steps=300, **kwargs):
    """Optimize a band with attached calculators or a factory(index, atoms, directory).

    Pass calculator (original spelling: calculator_factory) to replace the
    images' calculators. Omit both to use already attached calculators.

    Supply a positive finite maxstep directly or in optimizer_kwargs.
    If omitted, the selected optimizer keeps its own default.
    """
    factory = _calculator_factory(calculator, calculator_factory)
    climb = resolve_climb(climb, climb_after)
    run = PreparedRun.from_images(
        images, cell=cell, fixed_axes=fixed_axes, allow_tilt=allow_tilt, pressure_gpa=pressure_gpa,
    )
    boundary = run.boundary
    opts = boundary.solver_options(
        images, kwargs, reference=reference, modes=modes, selected=selected,
        complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1)
    if len(images) < 3:
        raise ValueError("relax requires an interior image")
    if type(steps) is not int or steps < 1 or not np.isfinite(fmax) or fmax <= 0:
        raise ValueError("provide positive steps and fmax")
    _prepare_optimizer(opts)
    folder = None if workdir is None else Path(workdir)
    if folder is not None:
        check_fresh_run(folder)
        folder.mkdir(parents=True, exist_ok=True)
    if factory is not None:
        attach(images, factory, folder)
    opts.setdefault("logfile", folder / "phoneb.opt.log" if folder else None)
    opts.setdefault("trajectory", folder / "phoneb.traj" if folder else None)
    result, _, _ = _solve(
        run, **opts, pressure_gpa=pressure_gpa, climb=climb, climb_after=climb_after,
        fmax=fmax, steps=steps,
        _band_factory=partial(PhoNEB._from_options, boundary),
    )
    boundary.validate(result.band.images)
    return result


def release(images, reference, modes, stages, *, cell, calculator=None, calculator_factory=None,
            fixed_axes=None, allow_tilt=False, complete_endpoint=False, workdir=None, pressure_gpa=0.,
            k=0.2, cell_scale=None, fmax=0.03, steps=150, pre_fmax=0.10, pre_steps=50,
            maxstep=0.05, image_executor=None, degeneracy_cm1=0.1):
    """Optimize cumulative Gamma selections. Final "all" releases only internal modes.

    Each stage runs ordinary then climbing-image NEB. Pass calculator or
    calculator_factory, a factory(image_index, atoms, directory) that creates
    a fresh calculator per image. The directory is None for in-memory runs.
    """
    factory = _calculator_factory(calculator, calculator_factory)
    if factory is None:
        raise TypeError("release requires a calculator factory")
    if workdir is not None:
        check_fresh_run(Path(workdir))
    rows, bands = _release(
        images, reference, modes, stages, cell=cell, calculator_factory=factory,
        fixed_axes=fixed_axes, allow_tilt=allow_tilt, complete_endpoint=complete_endpoint,
        workdir=workdir, pressure_gpa=pressure_gpa, k=k, cell_scale=cell_scale,
        fmax=fmax, steps=steps, pre_fmax=pre_fmax, pre_steps=pre_steps,
        maxstep=maxstep, image_executor=image_executor, degeneracy_cm1=degeneracy_cm1)
    return Result.from_stages(rows, bands)


def _release(images, reference, modes, stages, *, calculator_factory,
             cell, fixed_axes=None, allow_tilt=False, legacy_factory=False,
             complete_endpoint=False, workdir=None,
             pressure_gpa=0., k=0.2, cell_scale=None, fmax=0.03,
             steps=150, pre_fmax=0.10, pre_steps=50, maxstep=0.05,
             image_executor=None, degeneracy_cm1=0.1):
    if not legacy_factory and any(type(limit) is not int or limit < 1 for limit in (pre_steps, steps)):
        raise ValueError("provide positive pre_steps and steps")
    stages = list(stages)
    if not stages or not np.isfinite([pre_fmax, fmax, maxstep]).all() or min(fmax, pre_fmax, maxstep) <= 0:
        raise ValueError("provide stages and positive finite optimizer tolerances")
    run = PreparedRun.from_images(
        images, cell=cell, fixed_axes=fixed_axes, allow_tilt=allow_tilt, pressure_gpa=pressure_gpa,
    )
    boundary = run.boundary
    if len(images) < 3:
        raise ValueError("provide cell policy and a band with an interior")
    prepared = prepare_stages(images, reference, modes, stages, boundary,
                              complete_endpoint, degeneracy_cm1)
    return execute_stages(images, reference, prepared, boundary, calculator_factory=calculator_factory,
                          legacy_factory=legacy_factory, workdir=workdir, pressure_gpa=pressure_gpa,
                          k=k, cell_scale=cell_scale, fmax=fmax, steps=steps, pre_fmax=pre_fmax,
                          pre_steps=pre_steps, maxstep=maxstep, image_executor=image_executor)


def execute_stages(images, reference, prepared, boundary, *, calculator_factory, workdir,
                   pressure_gpa, k, cell_scale, fmax, steps, pre_fmax, pre_steps, maxstep,
                   image_executor, legacy_factory=False, validate_geometry=None):
    from .core import run_vcneb
    from .continuous_projection import continuous_reference_coordinates
    from ase.io import write

    if workdir is not None and any(Path(workdir).glob("stage_*")):
        raise FileExistsError("workdir already contains release stages")
    records, bands = [], []
    seed = images
    for i, (options, info) in enumerate(prepared):
        folder = Path(workdir) / f"stage_{i}" if workdir is not None else None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=False)
        band = [a.copy() for a in seed]
        boundary.validate(band)
        if validate_geometry is not None:
            options = dict(options, candidate_validator=validate_geometry)
        if legacy_factory:
            for j, a in enumerate(band):
                a.calc = calculator_factory(i, j, a)
        else:
            attach(band, calculator_factory, folder)
        counts = {}
        for name, climb, tol, limit in [("ordinary", False, pre_fmax, pre_steps),
                                        ("ci", True, fmax, steps)]:
            chain, opt = run_vcneb(
                band, **options, pressure_gpa=pressure_gpa, k=k, cell_scale=cell_scale,
                optimizer="FIRE", optimizer_kwargs={"maxstep": maxstep}, climb=climb,
                fmax=tol, steps=limit, image_executor=image_executor,
                logfile=str(folder / f"{name}.log") if folder else None,
                trajectory=str(folder / f"{name}.traj") if folder else None)
            gradient = -chain.get_forces()
            force = chain.gradient_norm(gradient)
            if not chain.converged(gradient, tol) or chain.climb != climb:
                raise RuntimeError(f"stage {i} {name} failed, fmax={force:.6g}")
            counts[name] = int(opt.nsteps)
        seed = chain.evaluated_snapshot_images()
        boundary.validate(seed)
        continuous_reference_coordinates(seed, reference)
        record = _stage_record(i, info, chain, force, counts, records)
        if folder:
            write(folder / "final.traj", seed)
            (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        records.append(record)
        bands.append(seed)
    return records, bands


def _stage_record(i, info, chain, force, counts, records):
    previous = records[-1] if records else None
    first_endpoints = records[0]["endpoints_eV"] if records else None
    h = chain.enthalpies
    peak = int(np.argmax(h))
    if h[peak] <= max(h[0], h[-1]):
        raise RuntimeError(f"stage {i} has no interior barrier above both endpoints")
    if previous is not None and not np.allclose(h[[0,-1]], first_endpoints, rtol=0, atol=1e-5):
        raise RuntimeError("endpoint enthalpies changed across release stages")
    barrier = float(h[peak]-h[0])
    drop = previous["forward_eV"] - barrier if previous is not None else None
    return dict(**info, converged=True, climb_active=bool(chain.climb), peak_index=peak,
                  forward_eV=barrier, reverse_eV=float(h[peak]-h[-1]),
                  drop_eV=drop, endpoints_eV=h[[0,-1]].tolist(), steps=counts,
                  ci_fmax_eV_A=force, enthalpies_eV=h.tolist())
