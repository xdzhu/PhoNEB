"""Direct imports used by scripts before the 0.2 module split."""

from phoneb import band, config, core, material_runner, path, workflow
from phoneb.epitaxial_boundary import clamped_plane_vcneb_boundary
from phoneb.slab_boundary import symmetric_inplane_vcneb_boundary


def test_legacy_modules_expose_the_same_objects():
    assert band.clamped_plane_vcneb_boundary is clamped_plane_vcneb_boundary
    assert band.symmetric_inplane_vcneb_boundary is symmetric_inplane_vcneb_boundary
    assert config.prepare_stages is workflow.prepare_stages
    assert workflow.CellBoundary is band.CellBoundary
    assert material_runner.interpolate is path.interpolate
    assert material_runner.validate_path_geometry is core.validate_path_geometry
    assert material_runner.run_vcneb is core.run_vcneb


def test_analysis_uses_the_same_geometry_as_the_band():
    from phoneb import analysis, continuous_projection, periodic_path

    assert analysis.cell_matrix is core.cell_matrix
    assert analysis.deformation_from_cell is core.deformation_from_cell
    assert continuous_projection.deformation_from_cell is core.deformation_from_cell
    assert periodic_path.validate_path_geometry is core.validate_path_geometry
