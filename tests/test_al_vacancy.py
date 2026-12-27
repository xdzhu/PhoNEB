"""Test the two example entry points without a DFT executable or real potentials."""
from importlib import import_module
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase.io import read


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "al_vacancy"


@pytest.fixture(autouse=True)
def isolated_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLE))


@pytest.mark.parametrize("name, flag", [("vasp", "--inputs"), ("abacus", "--pseudo")])
def test_preview_and_missing_inputs(name, flag, tmp_path, capsys):
    script = import_module(f"{name}_neb")
    script.main([])
    assert "7 images, 31 atoms, longest hop 2.863782" in capsys.readouterr().out
    with pytest.raises(SystemExit) as err:
        script.main(["--execute", "--command", "unused", flag, "missing"])
    assert err.value.code == 2
    assert "Missing or empty" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_vasp_writes_two_steps_without_launching(tmp_path, monkeypatch):
    from ase.calculators.vasp import create_input
    from phoneb.vasp import collect_vasp_params

    import al_vacancy
    import vasp_neb

    pp = tmp_path / "potpaw_PBE" / "Al"
    pp.mkdir(parents=True)
    # Only a dataset label for the input writer, never used for evaluation.
    (pp / "POTCAR").write_text("TITEL = PAW_PBE Al\n")
    monkeypatch.setenv("VASP_PP_PATH", str(tmp_path))
    monkeypatch.setattr(create_input, "cfg", {"VASP_PP_PATH": str(tmp_path)}, raising=False)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("INCAR", "KPOINTS"):
        shutil.copyfile(EXAMPLE / "vasp" / name, inputs / name)
    shutil.copyfile(pp / "POTCAR", inputs / "POTCAR")
    monkeypatch.setattr(vasp_neb, "run", lambda calculator, workdir: calculator)
    factory = vasp_neb.main(["--execute", "--command", "unused", "--inputs", str(inputs)])
    atoms, _ = al_vacancy.endpoints()
    target = tmp_path / "image"
    calc = factory(0, atoms, target)
    for _ in range(2):
        calc.write_input(atoms)
        np.testing.assert_allclose(read(target / "POSCAR").positions, atoms.positions)
        atoms.positions[0, 0] += 0.01
    assert (target / "POTCAR").read_bytes() == (inputs / "POTCAR").read_bytes()
    params = create_input.GenerateVaspInput()
    params.read_incar(str(target / "INCAR"))
    params.read_kpoints(str(target / "KPOINTS"))
    settings = collect_vasp_params(params)
    assert settings["encut"] == 400
    assert settings["ediff"] == pytest.approx(1e-7)
    assert settings["nsw"] == 0
    assert tuple(settings["kpts"]) == (4, 4, 4)


def test_abacus_receives_the_scf_settings(tmp_path, monkeypatch):
    import abacus_neb
    import al_vacancy

    pseudo = tmp_path / "Al.upf"
    pseudo.write_text("placeholder")
    adapter = SimpleNamespace(Abacus=SimpleNamespace, AbacusProfile=lambda command: command)
    monkeypatch.setitem(sys.modules, "ase.calculators.abacus", adapter)
    monkeypatch.setattr(abacus_neb, "run", lambda calculator, workdir: calculator)
    factory = abacus_neb.main(["--execute", "--command", "unused", "--pseudo", pseudo.name])
    target = tmp_path / "image"
    calc = factory(0, al_vacancy.endpoints()[0], target)
    assert (calc.directory, calc.profile) == (str(target), "unused")
    assert (calc.calculation, calc.basis_type, calc.ecutwfc) == ("scf", "pw", 80)
    assert (calc.cal_force, calc.cal_stress, calc.out_stru) == (1, 1, 1)
    assert Path(calc.pseudo_dir) / calc.pp["Al"] == pseudo
    assert calc.basis == {}
    assert calc.kpts == (4, 4, 4)


def test_complete_flow_with_emt(tmp_path):
    from ase.calculators.emt import EMT

    import al_vacancy

    directories = []

    def calculator(index, atoms, directory):
        assert directory.is_dir() and directory not in directories
        directories.append(directory)
        return EMT()

    run = tmp_path / "test"
    result = al_vacancy.run(calculator, run)
    assert len(directories) == 2 + 7
    assert result.converged and result.climb_active
    energies = [a.get_potential_energy() for a in read(run / "final.traj", ":")]
    assert len(energies) == 7
    assert max(energies) - energies[0] == pytest.approx(result.barrier_eV)
    with pytest.raises(FileExistsError):
        al_vacancy.run(calculator, run)
