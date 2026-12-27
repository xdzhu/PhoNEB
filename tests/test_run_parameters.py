"""Input precedence and defaults shared with the 0.1.0 entry points."""

import json

import pytest
from ase import Atoms
from ase.io import write

from phoneb import material_runner
from phoneb.config import PreparedRun, RunConfig, prepare
from phoneb.demo import example_inputs


def _config(tmp_path, **options):
    path = tmp_path / "run.json"
    data = {
        "schema_version": 1, "backend": "ase", "initial": "a.traj",
        "final": "b.traj", "workdir": "run", **options,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return RunConfig.from_file(path)


def _advanced(tmp_path, *flags):
    return material_runner.parse_args([
        "--initial", str(tmp_path / "a.traj"), "--final", str(tmp_path / "b.traj"),
        "--workdir", str(tmp_path / "advanced"), *flags,
    ])


def test_shared_defaults_preserve_distinct_path_conventions(tmp_path):
    config = _config(tmp_path, cell_mode="full", maxstep=None)
    cli = _advanced(tmp_path, "--cell-mode", "full")
    assert cli.cell == config.cell == "unfixed"
    assert cli.cell_interpolation == config.cell_interpolation == "log_strain"
    assert cli.n_images == config.n_images == 7
    assert cli.fmax == config.fmax_ev_per_angstrom == 0.1
    assert cli.k == config.k == 0.2
    assert cli.steps == config.steps == 300
    assert cli.maxstep is config.maxstep is None
    assert cli.optimizer == config.optimizer == "FIRE"
    assert config.mic and config.align_translation
    assert not cli.mic and not cli.align_translation


@pytest.mark.parametrize("field", ["cell", "align_cells", "climb", "steps"])
def test_explicit_null_is_not_an_omitted_field(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        _config(tmp_path, **{field: None})


def test_prepared_chain_keeps_its_parameters_and_honors_cli_actions(tmp_path):
    initial = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]], cell=[6] * 3, pbc=True)
    final = initial.copy()
    final.positions[1, 2] = 1.25
    write(tmp_path / "a.traj", initial)
    write(tmp_path / "b.traj", final)
    params = {"asap_cutoff": True}
    symbol = "ase.calculators.emt:EMT"
    config = _config(tmp_path, n_images=3, cell="fixed", calculator={
        "kind": "ase_class", "symbol": symbol, "parameters": params,
    })
    prepared = prepare(config)
    args = _advanced(
        tmp_path, "--cell", "fixed", "--n-images", "3", "--calculator", symbol,
        "--parameters-json", "{}", "--require-continuous-periodic-lift",
        "--static-only", "--static-endpoints", "final",
    )
    material_runner.execute(args, prepared=prepared)
    workdir = tmp_path / "advanced"
    summary = json.loads((workdir / "ase_static_summary.json").read_text(encoding="utf-8"))
    assert summary["calculator_parameters"] == params
    assert summary["periodic_path_lift_gate"]["physical_geometry_changed"] is False
    assert [row["index"] for row in summary["static_endpoints"]] == [2]
    assert not (workdir / "phoneb_summary.json").exists()
    assert not (workdir / "initial-phoneb.traj").exists()


@pytest.mark.parametrize(("invalid", "message"), [
    ({"unknown": True}, "unknown calculator field"),
    ({"command": 123}, "calculator.command must be a string"),
    ({"factory_kwargs": None}, "calculator.factory_kwargs must be a mapping"),
])
def test_direct_execution_validates_calculator_like_json(tmp_path, invalid, message):
    calculator = {
        "kind": "factory", "symbol": "phoneb.backends:make_ase_cp2k_factory",
        "command": "cp2k_shell.psmp", **invalid,
    }
    with pytest.raises(ValueError, match=message):
        _config(tmp_path, backend="cp2k", calculator=calculator)
    config = RunConfig(
        backend="cp2k", initial=tmp_path / "a.traj", final=tmp_path / "b.traj",
        workdir=tmp_path / "run", calculator=calculator,
    )
    with pytest.raises(ValueError, match=message):
        config.validate_execution()


def test_in_memory_preflight_rechecks_geometry_when_threshold_changes(tmp_path):
    _, _, images = example_inputs()
    run = PreparedRun.from_images(images[::4], cell="fixed")
    args = _advanced(tmp_path, "--cell", "fixed", "--n-images", "3", "--validate-only")
    material_runner.execute(args, prepared=run)
    report = tmp_path / "advanced" / "phoneb_run_preflight.json"
    assert json.loads(report.read_text(encoding="utf-8"))["initial_path_geometry"]["valid"]
    assert all(image.calc is None for image in run.images)

    args.minimum_endpoint_separation = 10.0
    with pytest.raises(ValueError, match="endpoint extended-coordinate separation"):
        material_runner.execute(args, prepared=run)


def test_in_memory_invalid_chain_stops_before_loading_a_calculator(tmp_path):
    _, _, images = example_inputs()
    run = PreparedRun.from_images(images[::4], cell="fixed")
    args = _advanced(
        tmp_path, "--cell", "fixed", "--n-images", "3", "--calculator", "phoneb.demo:Pair",
        "--minimum-endpoint-separation", "10",
    )

    def unexpected_loader(symbol):
        pytest.fail(f"loaded {symbol} before checking path geometry")

    with pytest.raises(ValueError, match="endpoint extended-coordinate separation"):
        material_runner.execute(args, prepared=run, symbol_loader=unexpected_loader)
    assert not (tmp_path / "advanced" / "phoneb_run_preflight.json").exists()
