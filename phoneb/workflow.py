"""Ordinary and staged optimizations using the same image factories."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import numpy as np

from .band import CellBoundary, PhoNEB
from .phonons import _subspace


def attach(images, factory, workdir):
    """In-memory factories get None. File-based calculations use isolated directories."""
    if workdir is None:
        for index, image in enumerate(images):
            image.calc = factory(index, image, None)
    else:
        from .backends import attach_image_calculators
        attach_image_calculators(images, workdir=workdir, factory=factory)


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

    @property
    def reverse_eV(self):
        return self.barrier_eV - self.reaction_eV


def resolve_climb(climb, after):
    if climb is not None and type(climb) is not bool:
        raise ValueError("climb must be boolean")
    if after is not None:
        if type(after) is not int or after < 0:
            raise ValueError("climb_after must be a non-negative integer")
        if climb is False:
            raise ValueError("climb=False conflicts with climb_after")
        return True
    return bool(climb)


def relax(images, *, cell, fixed_axes=None, allow_tilt=False, pressure_gpa=0.,
          calculator_factory=None, workdir=None, climb=None, climb_after=None,
          reference=None, modes=None, selected=None, complete_endpoint=False,
          degeneracy_cm1=0.1, fmax=0.10, steps=300, **kwargs):
    """Optimize a band with attached calculators or a factory(index, atoms, directory)."""
    from .core import run_vcneb
    climb = resolve_climb(climb, climb_after)
    boundary = CellBoundary.from_images(images, cell, fixed_axes, allow_tilt, pressure_gpa)
    opts = boundary.solver_options(
        images, kwargs, reference=reference, modes=modes, selected=selected,
        complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1)
    if len(images) < 3:
        raise ValueError("relax requires an interior image")
    if type(steps) is not int or steps < 1 or not np.isfinite(fmax) or fmax <= 0:
        raise ValueError("provide positive steps and fmax")
    folder = None if workdir is None else Path(workdir)
    if folder is not None:
        from .config import check_fresh_run
        check_fresh_run(folder)
        folder.mkdir(parents=True, exist_ok=True)
    if calculator_factory is not None:
        attach(images, calculator_factory, folder)
    opts.setdefault("logfile", folder / "phoneb.opt.log" if folder else None)
    opts.setdefault("trajectory", folder / "phoneb.traj" if folder else None)
    band, opt = run_vcneb(images, **opts, pressure_gpa=pressure_gpa, climb=climb,
                          climb_after=climb_after, fmax=fmax, steps=steps,
                          _band_factory=partial(PhoNEB._from_options, boundary))
    ok = band.converged(-band.get_forces(), fmax)
    boundary.validate(band.images)
    forward, reaction = band.barrier()
    return Result(band.evaluated_snapshot_images(), forward, reaction,
                  ok and (not climb or band.climb), bool(band.climb),
                  boundary.report(), band, opt)


def release(images, reference, modes, stages, *, cell, calculator_factory, fixed_axes=None,
            allow_tilt=False, complete_endpoint=False, workdir=None, pressure_gpa=0.,
            k=0.2, cell_scale=None, fmax=0.03, steps=150, pre_fmax=0.10, pre_steps=50,
            maxstep=0.05, image_executor=None, degeneracy_cm1=0.1):
    """Optimize cumulative Gamma selections. Final "all" releases only internal modes.

    Each stage runs ordinary then climbing-image NEB. The factory receives
    (image_index, atoms, directory), where directory is None for in-memory runs.
    """
    if workdir is not None:
        from .config import check_fresh_run
        check_fresh_run(Path(workdir))
    rows, bands = _release(
        images, reference, modes, stages, cell=cell, calculator_factory=calculator_factory,
        fixed_axes=fixed_axes, allow_tilt=allow_tilt, complete_endpoint=complete_endpoint,
        workdir=workdir, pressure_gpa=pressure_gpa, k=k, cell_scale=cell_scale,
        fmax=fmax, steps=steps, pre_fmax=pre_fmax, pre_steps=pre_steps,
        maxstep=maxstep, image_executor=image_executor, degeneracy_cm1=degeneracy_cm1)
    last = rows[-1]
    boundary = {k: last[k] for k in ("cell", "fixed_axes", "allow_tilt", "cell_rank")}
    return Result(bands[-1], last["forward_eV"], float(np.diff(last["endpoints_eV"])[0]),
                  last["converged"], last["climb_active"], boundary,
                  stages=tuple(rows), bands=tuple(bands))


def prepare_stages(images, reference, modes, stages, boundary, complete_endpoint, degeneracy_cm1):
    """Validate all stage selections before any calculator can be created."""
    from .continuous_projection import continuous_reference_coordinates

    if len(images) < 3 or len(reference) != modes.n_atoms:
        raise ValueError("need matching reference modes and a band with an interior")
    if not stages or not isinstance(complete_endpoint, bool):
        raise ValueError("provide a non-empty stage list and boolean complete_endpoint")
    continuous_reference_coordinates(images, reference)
    if any(not np.allclose(a.get_masses(), reference.get_masses(), rtol=1e-4, atol=1e-6)
           for a in images) or not np.allclose(reference.get_masses(), modes.masses_amu, rtol=1e-4, atol=1e-6):
        raise ValueError("image, mode and reference masses must agree")
    prepared, prev = [], set()
    for i, stage in enumerate(stages):
        if isinstance(stage, str):
            if stage != "all":
                raise ValueError('the only named stage is "all"')
            stage = None
        if stage is not None and not isinstance(stage, (list, tuple, np.ndarray)):
            raise ValueError("each stage must be a list of mode indices or 'all'")
        if stage is None:
            if i != len(stages)-1:
                raise ValueError("full release must come last")
            options = boundary.options(len(reference))
            info = dict(selected=None, internal_rank=3*len(reference)-3,
                        **boundary.report(), endpoint_completed=False)
        else:
            options, info = _subspace(
                images, reference, modes, stage, boundary,
                complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1)
            new = set(info["selected"])
            if prepared and not prev < new:
                raise ValueError("stage selections must be strictly nested")
            prev = new
        prepared.append((options, info))

    return prepared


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
    boundary = CellBoundary.from_images(images, cell, fixed_axes, allow_tilt, pressure_gpa)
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
        h = chain.enthalpies
        peak = int(np.argmax(h))
        if h[peak] <= max(h[0], h[-1]):
            raise RuntimeError(f"stage {i} has no interior barrier above both endpoints")
        if records and not np.allclose(h[[0,-1]], records[0]["endpoints_eV"], rtol=0, atol=1e-5):
            raise RuntimeError("endpoint enthalpies changed across release stages")
        barrier = float(h[peak]-h[0])
        drop = records[-1]["forward_eV"] - barrier if records else None
        record = dict(**info, converged=True, climb_active=bool(chain.climb), peak_index=peak,
                      forward_eV=barrier, reverse_eV=float(h[peak]-h[-1]),
                      drop_eV=drop, endpoints_eV=h[[0,-1]].tolist(), steps=counts,
                      ci_fmax_eV_A=force, enthalpies_eV=h.tolist())
        if folder:
            write(folder / "final.traj", seed)
            (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        records.append(record)
        bands.append(seed)
    return records, bands
