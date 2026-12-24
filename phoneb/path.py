"""Construct initial paths independently of calculators."""
from .core import (infer_atom_mapping, interpolate_vcneb, path_geometry_diagnostics,
                   read_chain_trajectory, validate_atom_mapping, validate_path_geometry)

__all__ = ["interpolate", "infer_atom_mapping", "validate_atom_mapping",
           "validate_path_geometry", "path_geometry_diagnostics", "read_chain_trajectory"]


def interpolate(initial, final, n_images, *, mode=None, **options):
    """Include both endpoints. An optional mode perturbs only the initial path."""
    if mode is None:
        if "amplitude" in options:
            raise ValueError("amplitude needs a mode")
        return interpolate_vcneb(initial, final, n_images, **options)
    from .modes import mode_guided_path
    return mode_guided_path(initial, final, n_images, mode, **options)
