"""Public PhoNEB API and legacy scripts on the same ASE example."""

import json
from pathlib import Path
import shutil

import pytest

import phoneb
import vcneb
from phoneb import cli
from phoneb.core import VCNEB
from vcneb.core import VCNEB as LegacyVCNEB


def test_public_objects_are_shared():
    assert VCNEB is LegacyVCNEB
    assert phoneb.__version__ == vcneb.__version__
    for symbol in phoneb.__all__:
        assert getattr(phoneb, symbol) is getattr(vcneb, symbol)
    for symbol in ("Mode", "GammaModes", "mode_guided_path", "diagonalize_gamma_modes",
                   "project_path_onto_modes", "run_vcneb", "run_phonon_release"):
        assert hasattr(phoneb, symbol)


@pytest.mark.parametrize("name,command,default", [
    ("phoneb", cli.main, "phoneb.json"),
    ("vcneb", cli.vcneb_main, "varneb.json"),
    ("varneb", cli.varneb_main, "varneb.json"),
])
def test_defaults_and_emt(name, command, default, tmp_path, monkeypatch, capsys):
    example = Path(__file__).resolve().parents[1] / "examples/quickstart/ase_cu_fixed"
    monkeypatch.chdir(tmp_path)
    for filename in ("initial.vasp", "final.vasp", default):
        shutil.copyfile(example / filename, tmp_path / filename)
    for args in (["validate-config"], ["prepare"], ["run", "--execute"]):
        monkeypatch.setattr("sys.argv", [name, *args])
        assert command() == 0
    output = capsys.readouterr().out
    assert ("PhoNEB converged:" if name == "phoneb" else "VARNEB converged:") in output
    summary = json.loads(Path("run/vcneb_summary.json").read_text())
    # The two structures differ by a lattice translation.
    assert summary["converged"]
    assert abs(summary["barrier_enthalpy_eV"]) < 1e-9
