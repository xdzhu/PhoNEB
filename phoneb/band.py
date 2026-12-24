"""ASE bands and lattice-vector constraints shared by all PhoNEB workflows."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from ase.units import GPa

from .core import VCNEB, deformation_from_cell
from .epitaxial_boundary import clamped_plane_vcneb_boundary
from .slab_boundary import symmetric_inplane_vcneb_boundary


def cell_options(cell, fixed_axes=None, allow_tilt=False, pressure_gpa=0.0):
    """Normalize user choices before reading structures or starting calculators."""
    if cell not in ("fixed", "unfixed", "variable"):
        raise ValueError('cell must be "fixed", "unfixed" or "variable"')
    if fixed_axes not in (None, "ab", "c") or (cell != "fixed" and fixed_axes is not None):
        raise ValueError('use fixed_axes="c" or "ab" only with cell="fixed"')
    if type(allow_tilt) is not bool or (allow_tilt and fixed_axes != "ab"):
        raise ValueError('allow_tilt=True requires fixed_axes="ab"')
    if not np.isfinite(pressure_gpa):
        raise ValueError("pressure_gpa must be finite")
    if cell == "fixed" and fixed_axes != "ab" and pressure_gpa != 0:
        raise ValueError("fixed-cell and fixed-c slab calculations require zero pressure_gpa")
    return "unfixed" if cell == "variable" else cell


@dataclass(frozen=True)
class CellBoundary:
    """Allowed increments of the deformation gradient in the first image frame."""

    cell: str
    fixed_axes: str | None
    allow_tilt: bool
    reference: np.ndarray
    directions: np.ndarray  # nine rows, one column per allowed cell coordinate

    @property
    def rank(self):
        return self.directions.shape[1]

    def report(self):
        return dict(cell=self.cell, fixed_axes=self.fixed_axes,
                    allow_tilt=self.allow_tilt, cell_rank=self.rank)

    @classmethod
    def from_images(cls, images, cell, fixed_axes=None, allow_tilt=False, pressure_gpa=0.0):
        cell = cell_options(cell, fixed_axes, allow_tilt, pressure_gpa)
        if len(images) < 2:
            raise ValueError("provide at least two images")
        h = images[0].cell.array.copy()
        if not np.isfinite(h).all() or np.linalg.det(h) <= 1e-12:
            raise ValueError("need a right-handed, nonsingular reference cell")
        if fixed_axes == "c":
            # Express the slab in its own orthonormal frame. No rotation of
            # atomic positions or of endpoint cells is applied to the band.
            z = h[2] / np.linalg.norm(h[2])
            x = h[0] / np.linalg.norm(h[0])
            frame = np.column_stack([x, np.cross(z, x), z])
            if not np.allclose(h[:2] @ z, 0, atol=1e-10):
                raise ValueError('fixed_axes="c" requires c perpendicular to the ab plane')
            # Extract only the cell block. A one-atom template avoids a dense
            # 3N identity when a small phonon basis will be supplied.
            _, template = symmetric_inplane_vcneb_boundary(1, h @ frame)
            directions = np.column_stack([
                (frame @ col.reshape(3, 3) @ frame.T).ravel()
                for col in template[-9:, -3:].T
            ])
        elif fixed_axes == "ab":
            plane = clamped_plane_vcneb_boundary(1, h, allow_tilt=allow_tilt)
            directions = plane.mode_basis[-9:, -plane.cell_dofs:]
        else:
            directions = np.eye(9) if cell == "unfixed" else np.empty((9, 0))
        boundary = cls(cell, fixed_axes, allow_tilt, h, directions)
        boundary.validate(images)
        return boundary

    def validate(self, images):
        for i, image in enumerate(images):
            h = image.cell.array
            if not np.isfinite(h).all() or np.linalg.det(h) <= 1e-12:
                raise ValueError(f"image {i}: invalid lattice")
            if self.cell == "unfixed":
                continue
            if self.rank == 0:
                if not np.allclose(h, self.reference, atol=1e-10, rtol=0):
                    raise ValueError(f"image {i}: fixed-cell NEB requires identical cells")
                continue
            rows = [2] if self.fixed_axes == "c" else [0, 1]
            if not np.allclose(h[rows], self.reference[rows], atol=1e-9, rtol=0):
                raise ValueError(f"image {i}: fixed lattice vectors {self.fixed_axes} differ from image 0")
            delta = (deformation_from_cell(h, self.reference) - np.eye(3)).ravel()
            if not np.allclose(delta, self.directions @ (self.directions.T @ delta),
                               atol=1e-10, rtol=0):
                raise ValueError(f"image {i}: rotation or tilt incompatible with fixed_axes={self.fixed_axes!r}")

    def options(self, n_atoms, atomic=None):
        """Direct sum of independent atomic columns and allowed cell columns."""
        opts = dict(cell_mask=np.zeros((3, 3)) if self.rank == 0 else None)
        if self.fixed_axes:
            opts["candidate_validator"] = self.validate
        if atomic is None and self.rank in (0, 9):
            return opts
        size = 3 * n_atoms
        if atomic is None:
            atomic = np.eye(size)
        k = atomic.shape[1]
        basis = np.zeros((size + 9, k + self.rank))
        basis[:size, :k] = atomic
        basis[size:, k:] = self.directions
        return dict(opts, mode_basis=basis, constraint_mode="subspace")

    def solver_options(self, images, options, *, reference=None, modes=None, selected=None,
                       complete_endpoint=False, degeneracy_cm1=0.1):
        """Handle explicitly supplied joint atom/cell directions without clipping."""
        from .core import _validate_chain_compatibility
        _validate_chain_compatibility(images)
        options = options.copy()
        if "cell_mask" in options or "pressure" in options or "_band_factory" in options:
            raise ValueError("use cell, fixed_axes and pressure_gpa")
        if selected is not None:
            if reference is None or modes is None:
                raise ValueError("selected requires reference and modes")
            conflicts = {"mode_basis", "constraint_mode", "atom_mask", "candidate_validator"} & options.keys()
            if conflicts:
                raise ValueError(f"selected modes conflict with {sorted(conflicts)}")
            from .phonons import _subspace
            settings, _ = _subspace(images, reference, modes, selected, self,
                                    complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1)
            return dict(settings, **options)
        if reference is not None or modes is not None or complete_endpoint:
            raise ValueError("specify selected to restrict internal modes")
        basis = options.pop("mode_basis", None)
        if options.get("candidate_validator") is None:
            options.pop("candidate_validator", None)
        if basis is not None:
            if self.fixed_axes:
                raise ValueError("use selected modes for independent partial-cell constraints")
            options["mode_basis"] = basis
            if not self.rank and np.any(np.asarray(basis)[-9:]):
                raise ValueError("fixed-cell mode_basis must contain only atomic directions")
        settings = self.options(len(images[0]))
        if "candidate_validator" in settings and "candidate_validator" in options:
            extra = options.pop("candidate_validator")

            def check(candidates):
                self.validate(candidates)
                extra(candidates)

            settings["candidate_validator"] = check
        if options.get("constraint_mode") is None:
            options.pop("constraint_mode", None)
        if self.fixed_axes and "constraint_mode" in options:
            raise ValueError("fixed_axes determines the constraint mode")
        return dict(settings, **options)


class PhoNEB(VCNEB):
    """An ASE-compatible band. Choose cell='unfixed' or cell='fixed'.

    For cell='fixed', omit fixed_axes to keep the entire lattice, pass 'c'
    for a slab, or 'ab' to hold a substrate plane. Pressure is in GPa.
    """

    @classmethod
    def _from_options(cls, boundary, images, **options):
        """The workflow has already resolved axes, modal basis and pressure."""
        band = cls.__new__(cls)
        band.boundary = boundary
        VCNEB.__init__(band, images, **options)
        return band

    def __init__(self, images, *, cell, fixed_axes=None, allow_tilt=False,
                 pressure_gpa=0., climb=False, reference=None, modes=None, selected=None,
                 complete_endpoint=False, degeneracy_cm1=0.1, **kwargs):
        if type(climb) is not bool:
            raise ValueError("climb must be boolean")
        self.boundary = CellBoundary.from_images(images, cell, fixed_axes, allow_tilt, pressure_gpa)
        super().__init__(images, pressure=pressure_gpa * GPa, climb=climb,
                         **self.boundary.solver_options(
                             images, kwargs, reference=reference, modes=modes, selected=selected,
                             complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1))
