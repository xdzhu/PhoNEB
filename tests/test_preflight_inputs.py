"""User-facing preflight checks that must precede calculator construction."""
from fractions import Fraction
import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

import phoneb as ph
from phoneb import cli, material_runner
from phoneb.config import prepare_run
from phoneb.demo import Pair, example_inputs


def _config(tmp_path, **overrides):
    for name, x in [("a", [1, 4]), ("b", [4.2, 1.2])]:
        atoms = Atoms("H2", positions=[[p, 2, 2] for p in x], cell=[10]*3, pbc=True)
        write(tmp_path / f"{name}.traj", atoms)
    data = dict(schema_version=1, backend="ase", cell="fixed", mapping="identity",
                initial="a.traj", final="b.traj", n_images=3, workdir="run",
                calculator=dict(kind="ase_class", symbol="phoneb.demo:Pair"))
    path = tmp_path / "phoneb.json"
    path.write_text(json.dumps(dict(data, **overrides)))
    return str(path)


def test_identity_warning_precedes_execution_and_preserves_files(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path)
    config, report = prepare_run(path)
    trajectory = config.workdir / "initial-phoneb.traj"
    saved = report.read_bytes(), trajectory.read_bytes()
    assert read(trajectory, index=0).info["vcneb_path_metadata"]["mapping"] == [1, 0]

    monkeypatch.setattr(sys, "argv", ["phoneb", "prepare", path])
    assert cli.main() == 0
    out, warning = capsys.readouterr()
    assert out.splitlines() == [
        f"prepared calculator-free path: {trajectory}",
        "cell=fixed, fixed_axes=None",
        f"wrote preflight report: {report}",
    ]
    assert "identity" in warning and "2 atoms" in warning
    assert "0->1" in warning and "1->0" in warning and "0.98" in warning
    assert "align_translation" in warning and str(trajectory) in warning

    def execute(run, **kwargs):
        assert capsys.readouterr().err == warning
        assert all(a.calc is None for a in run.images)
        return {"converged": True}

    monkeypatch.setattr(material_runner, "execute_config", execute)
    monkeypatch.setattr(sys, "argv", ["phoneb", "run", path, "--execute"])
    assert cli.main() == 0
    assert (report.read_bytes(), trajectory.read_bytes()) == saved


@pytest.mark.parametrize("options", [{"mapping": "auto"}, {"align_translation": False},
                                     {"final": "a.traj"}])
def test_automatic_or_unchanged_mapping_is_quiet(tmp_path, monkeypatch, capsys, options):
    path = _config(tmp_path, **options)
    monkeypatch.setattr(sys, "argv", ["phoneb", "prepare", path])
    assert cli.main() == 0
    assert not capsys.readouterr().err


def test_long_mapping_preview_reports_truncation(tmp_path, monkeypatch, capsys):
    path = _config(tmp_path)
    atoms = Atoms("H6", positions=[[x, 2, 2] for x in (1, 2, 4, 7, 11, 16)],
                  cell=[35]*3, pbc=True)
    write(tmp_path / "a.traj", atoms)
    write(tmp_path / "b.traj", atoms[::-1])
    monkeypatch.setattr(sys, "argv", ["phoneb", "prepare", path])
    assert cli.main() == 0
    warning = capsys.readouterr().err
    assert "6 atoms" in warning and "4->1, ..." in warning and "5->0" not in warning


def test_check_after_mode_perturbation():
    a = Atoms("H2", positions=[[2, 2, 2], [4, 2, 2]], cell=[10]*3, pbc=True)
    b = a.copy()
    b.positions[:, 0] += [-0.2, 0.2]
    mode = ph.Mode([[1, 0, 0], [-1, 0, 0]])
    images = ph.interpolate(a, b, 3, mode=mode, amplitude=0.9, normalize=False,
                            minimum_distance=1.0)
    assert images[1].get_distance(0, 1) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="image 1 minimum interatomic distance"):
        ph.validate_path_geometry(images, minimum_distance=1.0)


@pytest.mark.parametrize("options, message", [
    ({"optimizer": "mistyped"}, "unknown PhoNEB optimizer"),
    ({"maxstep": 0.05, "optimizer_kwargs": {"maxstep": 0.05}}, "maxstep"),
    *[({"maxstep": value}, "maxstep") for value in (None, True, 0, -1, np.inf, np.nan, "0.1")],
    ({"maxstep": 10**400}, "maxstep"),
    ({"maxstep": Fraction(1, 10**400)}, "maxstep"),
])
def test_invalid_optimizer_options_have_no_side_effects(tmp_path, options, message):
    images = example_inputs()[2][::4]
    original = [Pair() for _ in images]
    for image, calc in zip(images, original):
        image.calc = calc
    factory = Mock(return_value=Pair())
    directory = tmp_path / "work"
    with pytest.raises(ValueError, match=message):
        ph.relax(images, cell="fixed", calculator_factory=factory, workdir=directory, **options)
    factory.assert_not_called()
    assert not directory.exists()
    assert [image.calc for image in images] == original


@pytest.mark.parametrize("optimizer", [
    "FIRE", "block-fire", "split_fire", "ImageScaledFIRE", "StagedFIRE",
    "BFGS", "LBFGS", "bfgs-linesearch",
])
def test_maxstep_matches_nested_option(optimizer):
    def run(**options):
        images = example_inputs()[2][::2]
        return ph.relax(images, cell="fixed", calculator_factory=lambda *_: Pair(),
                        optimizer=optimizer, steps=2, fmax=0.001, **options)

    extra = {"dt": 0.03} if optimizer == "FIRE" else {}
    expected = run(optimizer_kwargs=dict(extra, maxstep=0.006))
    original = extra.copy()
    actual = run(maxstep=0.006, optimizer_kwargs=extra if extra else None)
    assert extra == original
    assert actual.optimizer.nsteps == expected.optimizer.nsteps == 2
    assert actual.barrier_eV == expected.barrier_eV
    for a, b in zip(actual.images, expected.images):
        np.testing.assert_array_equal(a.positions, b.positions)
        np.testing.assert_array_equal(a.cell.array, b.cell.array)


def test_real_step_is_passed_as_float():
    result = ph.relax(example_inputs()[2][::4], cell="fixed", steps=1,
                      calculator_factory=lambda *_: Pair(), maxstep=Fraction(1, 20))
    assert type(result.optimizer.maxstep) is float
    assert result.optimizer.maxstep == 0.05
