"""User-facing preflight checks that must precede calculator construction."""
import json
import sys

import pytest
from ase import Atoms
from ase.io import read, write

import phoneb as ph
from phoneb import cli, material_runner
from phoneb.config import prepare_run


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
