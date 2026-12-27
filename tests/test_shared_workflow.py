"""Compatibility between in-memory bands, prepared jobs and the 0.1 adapters."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
from ase.io import write

import phoneb as ph
from phoneb import calculators, core, material_runner, workflow
from phoneb.config import PreparedRun, RunConfig, prepare
from phoneb.demo import Pair, example_inputs
from phoneb.epitaxial_boundary import clamped_plane_vcneb_boundary
from phoneb.phonons import gamma_modes_from_phonopy_eigenpairs, load_phonopy_gamma_eigenpairs
from phoneb.slab_boundary import symmetric_inplane_vcneb_boundary


def test_phonopy_shortcut_preserves_signed_frequencies_and_basis(tmp_path):
    ref, gamma, _ = example_inputs()
    path = tmp_path / "gamma.npz"
    np.savez(path, frequencies_thz=[0, 0, 0, -5, 7, 12],
             eigenvectors_mass_weighted=gamma.eigenvectors)
    old = gamma_modes_from_phonopy_eigenpairs(load_phonopy_gamma_eigenpairs(path), ref.get_masses())
    new = ph.GammaModes.from_phonopy_npz(path, reference=ref)
    for name in ("eigenvectors", "frequencies_cm1", "masses_amu", "eigenvalues_eV_per_A2_amu"):
        np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
    with pytest.raises(ValueError, match="incompatible"):
        ph.GammaModes.from_phonopy_npz(path, reference=ref[:1])


@pytest.mark.parametrize("axes,tilt", [("c", False), ("ab", False), ("ab", True)])
def test_in_memory_path_preserves_images_and_legacy_basis(axes, tilt):
    ref, _, images = example_inputs()
    images[2].positions[0, 1] += 0.3
    run = PreparedRun.from_images(images, cell="fixed", fixed_axes=axes, allow_tilt=tilt)
    assert run.images is images and run.images[2].positions[0, 1] == 5.3
    assert run.config is None and run.report_path is None
    if axes == "c":
        _, expected = symmetric_inplane_vcneb_boundary(len(ref), ref.cell.array)
    else:
        expected = clamped_plane_vcneb_boundary(len(ref), ref.cell.array, allow_tilt=tilt).mode_basis
    np.testing.assert_array_equal(run.boundary.options(len(ref))["mode_basis"], expected)


def test_file_factory_without_workdir_stops_before_first_image():
    _, _, images = example_inputs()
    constructor = Mock()
    with pytest.raises(ValueError, match="workdir"):
        ph.relax(images, cell="fixed", calculator_factory=calculators.factory(constructor))
    constructor.assert_not_called()
    assert all(image.calc is None for image in images)


def test_stage_preparation_registers_path_once(monkeypatch):
    from phoneb import continuous_projection

    ref, gamma, images = example_inputs()
    run = PreparedRun.from_images(images, cell="fixed", fixed_axes="c")
    register = Mock(wraps=continuous_projection.continuous_reference_coordinates)
    monkeypatch.setattr(continuous_projection, "continuous_reference_coordinates", register)
    stages = workflow.prepare_stages(
        images, ref, gamma, [[3], [3, 4], "all"], run.boundary, False, 0.1,
    )
    register.assert_called_once_with(images, ref)
    assert [info["cell_rank"] for _, info in stages] == [3, 3, 3]


def test_release_summary_uses_stored_results_only():
    ref, gamma, images = example_inputs()
    directories = []

    def make_calc(index, atoms, directory):
        directories.append(directory)
        return Pair()

    result = ph.release(images[::4], ref, gamma, [[3], "all"], cell="fixed",
                        calculator_factory=make_calc, fmax=0.003, steps=200)
    assert directories == [None] * 6
    for band in result.bands:
        for image in band:
            image.calc = None
    text = result.summary()
    assert "CI active" in text and "eV per cell" in text
    assert "[3]" in text and "all" in text and "--" in text
    assert f"{result.stages[-1]['drop_eV']:+.6f}" in text
    assert f"Reverse {result.reverse_eV:.6f}" in text


@pytest.mark.parametrize("cached,order", [(False, ["forces", "barrier"]), (True, ["barrier", "forces"])])
def test_final_energy_evaluation_order(monkeypatch, cached, order):
    _, _, images = example_inputs()
    run = PreparedRun.from_images(images, cell="fixed")
    calls = []
    band = Mock(climb=False)
    band.get_forces.side_effect = lambda: calls.append("forces") or np.zeros((1, 3))
    band.barrier.side_effect = lambda: calls.append("barrier") or (1.4, 0.3)
    band.converged.return_value = True
    monkeypatch.setattr(core, "run_vcneb", lambda *a, **kw: (band, None))
    result, reached, _ = workflow._solve(run, fmax=0.1, climb=True, use_optimizer_energies=cached)
    assert reached and not result.converged
    assert "CI inactive" in result.summary() and "Reverse 1.100000" in result.summary()
    assert calls == order


def test_config_and_python_use_identical_path_and_convergence(tmp_path):
    _, _, images = example_inputs()
    write(tmp_path / "a.traj", images[0])
    write(tmp_path / "b.traj", images[-1])
    source = tmp_path / "phoneb.json"
    source.write_text(json.dumps(dict(
        schema_version=1, backend="ase", initial="a.traj", final="b.traj", workdir="run",
        calculator=dict(kind="ase_class", symbol="phoneb.demo:Pair"),
        cell="fixed", mapping="identity", n_images=5, fmax_ev_per_angstrom=0.003,
        steps=200, k=0.2, climb=True, align_translation=False,
    )), encoding="utf-8")
    job = prepare(RunConfig.from_file(source))
    seed = [a.copy() for a in job.images]
    report = material_runner.execute_config(job, source=source)
    result = ph.relax(seed, cell="fixed", calculator_factory=lambda *_: Pair(),
                      fmax=0.003, steps=200, k=0.2, climb=True)
    assert report["mechanical_boundary"] == result.boundary
    assert report["climbing_image_active_final"] == result.climb_active
    assert report["converged"] == result.converged
    assert report["barrier_enthalpy_eV"] == result.barrier_eV
    assert report["reaction_enthalpy_eV"] == result.reaction_eV
    assert report["final_max_generalized_force_eV_per_A"] == result.band.gradient_norm(-result.band.get_forces())
    for actual, expected in zip(job.images, result.images):
        np.testing.assert_array_equal(actual.positions, expected.positions)
        np.testing.assert_array_equal(actual.cell.array, expected.cell.array)
