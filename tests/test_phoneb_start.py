"""First use of the installed PhoNEB API and command line."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from ase import Atoms

import phoneb
from phoneb import cli


def test_mode_guided_band():
    start = Atoms("Si2", positions=[[1, 1, 1], [3, 1, 1]], cell=[6]*3, pbc=True)
    end = start.copy()
    end.positions[1, 0] += 0.2
    mode = phoneb.Mode([[0, 1, 0], [0, -1, 0]])
    images = phoneb.mode_guided_path(start, end, 5, mode, amplitude=0.1)
    np.testing.assert_allclose(images[0].positions, start.positions)
    np.testing.assert_allclose(images[-1].positions, end.positions)
    np.testing.assert_allclose(images[2].positions[:, 1], [1.0707106781, 0.9292893219])


def test_no_arguments_shows_first_step(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["phoneb"])
    assert cli.main() == 0
    assert "phoneb init" in capsys.readouterr().out


def test_defaults_and_emt(tmp_path, monkeypatch, capsys):
    example = Path(__file__).resolve().parents[1] / "examples/quickstart/ase_cu_fixed"
    monkeypatch.chdir(tmp_path)
    for filename in ("initial.vasp", "final.vasp", "phoneb.json"):
        shutil.copyfile(example / filename, tmp_path / filename)
    for args in (["validate-config"], ["prepare"], ["run", "--execute"]):
        monkeypatch.setattr("sys.argv", ["phoneb", *args])
        assert cli.main() == 0
    assert "PhoNEB converged:" in capsys.readouterr().out
    run = Path("run")
    initial = json.loads((run / "phoneb_preflight.json").read_text())
    assert initial["calculator_attached"] is False
    runtime = json.loads((run / "phoneb_run_preflight.json").read_text())
    assert runtime["driver"] == "phoneb.material_runner"
    summary = json.loads((run / "phoneb_summary.json").read_text())
    assert summary["converged"]
    assert abs(summary["barrier_enthalpy_eV"]) < 1e-9


def test_existing_band_is_left_intact(tmp_path):
    from phoneb.config import _check_workdir_layout
    old = tmp_path / "initial-vcneb.traj"
    old.write_bytes(b"saved band")
    with pytest.raises(FileExistsError, match="new workdir"):
        _check_workdir_layout(tmp_path)
    assert old.read_bytes() == b"saved band"
