"""Run the installed-style CLI on isolated analytic structures and ASE/EMT."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
from ase.io import read, write

import phoneb as ph
from phoneb import cli, material_runner
from phoneb.demo import example_inputs

CU = Path(__file__).parents[1] / "examples/quickstart/ase_cu_fixed"


def config(tmp_path, **kwargs):
    for name in ("initial.vasp", "final.vasp"):
        shutil.copyfile(CU / name, tmp_path / name)
    data = json.loads((CU / "phoneb.json").read_text())
    path = tmp_path / "phoneb.json"
    path.write_text(json.dumps(dict(data, **kwargs)))
    return path


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["phoneb", *map(str, args)])
    return cli.main()


@pytest.mark.parametrize("cell,axes,tilt", [
    ("unfixed", None, False), ("variable", None, False),
    ("fixed", "c", False), ("fixed", "ab", False), ("fixed", "ab", True),
])
def test_shared_boundary(tmp_path, monkeypatch, cell, axes, tilt):
    path = config(tmp_path, cell=cell, fixed_axes=axes, allow_tilt=tilt)
    assert invoke(monkeypatch, "run", path, "--execute") == 0
    work = tmp_path / "run"
    report = json.loads((work / "phoneb_preflight.json").read_text())
    actual = json.loads((work / "phoneb_summary.json").read_text())
    images = read(work / "initial-phoneb.traj", index=":")
    band = ph.PhoNEB(images, cell=cell, fixed_axes=axes, allow_tilt=tilt)
    assert actual["mechanical_boundary"] == report["mechanical_boundary"] == band.boundary.report()
    assert actual["requires_stress"]
    assert actual["cell"] == ("fixed" if axes else "unfixed")


def test_bad_geometry_or_ci_never_prepared(tmp_path, monkeypatch):
    path = config(tmp_path, minimum_endpoint_separation=1.)
    assert invoke(monkeypatch, "prepare", path) == 2
    assert not (tmp_path / "run").exists()
    path = config(tmp_path, climb=False, climb_after=1)
    assert invoke(monkeypatch, "prepare", path) == 2
    assert not (tmp_path / "run").exists()


def test_validation_preserves_results(tmp_path, monkeypatch):
    path = config(tmp_path)
    assert invoke(monkeypatch, "run", path, "--execute") == 0
    work = tmp_path / "run"
    def contents():
        return {f.relative_to(work): f.read_bytes() for f in work.rglob("*") if f.is_file()}
    saved = contents()
    with pytest.raises(FileExistsError, match="previous execution"):
        material_runner.main(["--initial", str(tmp_path / "initial.vasp"), "--final",
                              str(tmp_path / "final.vasp"), "--workdir", str(work),
                              "--cell", "fixed", "--validate-only"])
    assert contents() == saved


def test_missing_symbol_reports_error(tmp_path, monkeypatch, capsys):
    path = config(tmp_path, calculator=dict(kind="ase_class", symbol="no_such_code:Class"))
    assert invoke(monkeypatch, "run", path, "--execute") == 2
    assert "calculator.symbol" in capsys.readouterr().err


def test_release_json(tmp_path, monkeypatch):
    ref, modes, images = example_inputs()
    for name, image in [("ref", ref), ("initial", images[0]), ("final", images[-1])]:
        write(tmp_path / (name + ".traj"), image)
    np.savez(tmp_path / "gamma.npz", frequencies_thz=np.array([0, 0, 0, -5, 7, 12]),
             eigenvectors_mass_weighted=modes.eigenvectors)
    path = config(tmp_path, n_images=5, cell="fixed", initial="initial.traj", final="final.traj",
                  steps=200, fmax_ev_per_angstrom=.003, climb=True,
                  release=dict(stages=[[3], [3, 4], "all"], reference="ref.traj",
                               phonopy_npz="gamma.npz", pre_steps=100),
                  calculator=dict(kind="ase_class", symbol="phoneb.demo:Pair"))
    assert invoke(monkeypatch, "prepare", path) == 0
    assert invoke(monkeypatch, "run", path, "--execute") == 0
    work = tmp_path / "run"
    report = json.loads((work / "phoneb_summary.json").read_text())
    assert [r["forward_eV"] for r in report["stages"]] == pytest.approx([1.30, 1.12, 1.], abs=.002)
    assert [r["cell_rank"] for r in report["stages"]] == [0, 0, 0]
    assert len(list(work.glob("stage_*/image_*"))) == 15


@pytest.mark.parametrize("axes,rank", [("c", 3), ("ab", 1)])
def test_band_with_selected_modes(axes, rank):
    ref, gamma, images = example_inputs()
    b = ph.PhoNEB(images, cell="fixed", fixed_axes=axes,
                  reference=ref, modes=gamma, selected=[3])
    x = b.get_x().reshape(7, -1)
    x[:, :6] += [.1, .2, .3, -.1, -.2, -.3]
    b.set_x(x.ravel())
    delta = images[4].positions - ref.positions
    np.testing.assert_allclose(delta, [[.1, 0, 0], [-.1, 0, 0]], atol=1.e-10)
    assert b.boundary.rank == rank


def test_aliases_and_cli_demo(monkeypatch, capsys):
    assert invoke(monkeypatch, "demo") == 0
    assert "1.120" in capsys.readouterr().out
    with pytest.raises(SystemExit) as version:
        invoke(monkeypatch, "--version")
    assert version.value.code == 0
    assert capsys.readouterr().out.strip() == ph.__version__
    ref, _, band = example_inputs()
    trial = ph.interpolate(band[0], band[-1], 5, mode=ph.Mode([[0, 1, 0], [0, -1, 0]]), amplitude=.1)
    assert trial[2].positions[0, 1] > ref.positions[0, 1]
    assert ph.PhoNEB(band, cell="variable").boundary.cell == "unfixed"


def test_delayed_ci_not_reached(tmp_path, monkeypatch):
    path = config(tmp_path, climb=True, climb_after=3)
    assert invoke(monkeypatch, "run", path, "--execute", "--strict") == 3
    summary = json.loads((tmp_path / "run/phoneb_summary.json").read_text())
    assert summary["status"] == "ci_not_activated"
    assert not summary["climbing_image_active_final"]
    assert not summary["converged"]


def test_partial_cell_release_from_json(tmp_path, monkeypatch):
    from ase.calculators.fd import FiniteDifferenceCalculator
    from test_cell_api import Energy

    ref, modes, images = example_inputs()
    for name, image in [("ref", ref), ("initial", images[0]), ("final", images[-1])]:
        write(tmp_path / (name + ".traj"), image)
    np.savez(tmp_path / "gamma.npz", frequencies_thz=np.array([0, 0, 0, -5, 7, 12]),
             eigenvectors_mass_weighted=modes.eigenvectors)
    path = config(tmp_path, n_images=3, cell="fixed", fixed_axes="c", cell_scale_A=12.,
                  initial="initial.traj", final="final.traj",
                  steps=200, fmax_ev_per_angstrom=.003, climb=True,
                  release=dict(stages=[[3], [3, 4], "all"], reference="ref.traj",
                               phonopy_npz="gamma.npz", pre_steps=100))
    def calculator(**kwargs):
        return FiniteDifferenceCalculator(Energy(), eps_disp=1.e-5, eps_strain=1.e-6,
                                          force_consistent=False)
    monkeypatch.setattr(material_runner, "_load_symbol", lambda _: calculator)
    assert invoke(monkeypatch, "run", path, "--execute", "--strict") == 0
    report = json.loads((tmp_path / "run/phoneb_summary.json").read_text())
    assert [r["cell_rank"] for r in report["stages"]] == [3]*3
    assert [r["forward_eV"] for r in report["stages"]] == pytest.approx([1.345, 1.165, 1.045], abs=.002)
    assert report["fixed_axes"] == "c"


def test_single_stage_relax(tmp_path):
    ref, modes, images = example_inputs()
    from phoneb.demo import Pair
    result = ph.relax(images, reference=ref, modes=modes, selected=[3, 4],
                      calculator_factory=lambda *_: Pair(), cell="fixed", workdir=tmp_path,
                      climb=True, fmax=.003)
    assert result.converged and result.barrier_eV == pytest.approx(1.12, abs=.002)


def test_resumed_chain_cannot_change_c(tmp_path):
    _, _, images = example_inputs()
    write(tmp_path / "initial.traj", images[0])
    write(tmp_path / "final.traj", images[-1])
    images[4].cell[2, 2] += 1.
    write(tmp_path / "resume.traj", images)
    with pytest.raises(ValueError, match="image 4"):
        material_runner.main(["--initial", str(tmp_path / "initial.traj"), "--final",
                              str(tmp_path / "final.traj"), "--workdir", str(tmp_path / "new"),
                              "--resume-snapshot", str(tmp_path / "resume.traj"), "--n-images", "9",
                              "--cell", "fixed", "--fixed-axes", "c", "--validate-only"])
