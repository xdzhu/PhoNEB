"""Command-line interface for PhoNEB."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

from .backends import backend_capability_matrix, get_backend_spec
from .config import RunConfig, prepare, prepare_run
from .optimizer_registry import optimizer_capability_matrix
from .version import __version__


_CONFIG_TEMPLATE = {
    "schema_version": 1,
    "backend": "vasp",
    "initial": "initial/POSCAR",
    "final": "final/POSCAR",
    "workdir": "runs/example",
    "n_images": 7,
    "fmax_ev_per_angstrom": 0.10,
    "k": 0.20,
    "pressure_gpa": 0.0,
    "cell": "unfixed",
    "mapping": "auto",
    "optimizer": "FIRE",
    "steps": 300,
    "image_workers": 0,
    "calculator": {
        "kind": None,
        "symbol": None,
        "parameters": {},
        "command": "",
        "factory_kwargs": {},
    },
}


def _print_backends(as_json: bool) -> int:
    rows = backend_capability_matrix()
    if as_json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    print("backend  executable      variable-cell  status       adapter")
    print("-------  ---------------  -------------  -----------  ----------------")
    for row in rows:
        print(
            f"{row['name']:<8} {row['executable']:<15} "
            f"{'yes' if row['variable_cell'] else 'no':<13} "
            f"{row['status']:<11} {row['python_adapter']}"
        )
    return 0


def _print_optimizers(as_json: bool) -> int:
    """List path optimizers without importing or selecting a calculator."""

    rows = optimizer_capability_matrix()
    if as_json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    print("optimizer          family       backend-independent  notes")
    print("------------------  -----------  -------------------  ------------------------------")
    for row in rows:
        print(
            f"{row['name']:<18}  {row['family']:<11}  "
            f"{str(row['backend_independent']).lower():<19}  {row['notes']}"
        )
    return 0


def _doctor(as_json: bool, selected: str | None) -> int:
    rows = backend_capability_matrix()
    if selected:
        get_backend_spec(selected)
        rows = [row for row in rows if row["name"] == selected.lower()]
    executable_candidates = {
        "ase": (),
        "abacus": ("abacus",),
        "vasp": ("vasp_std", "vasp_gam", "vasp_ncl"),
        "qe": ("pw.x",),
        "lammps": ("lammps", "lmp", "lmp_mpi"),
        "cp2k": ("cp2k_shell", "cp2k_shell.psmp"),
        "abinit": ("abinit",),
    }
    for row in rows:
        module = {
            "ase": "ase.calculators.calculator",
            "abacus": "ase.calculators.abacus",
            "vasp": "ase.calculators.vasp",
            "qe": "ase.calculators.espresso",
            "lammps": "ase.calculators.lammpsrun",
            "cp2k": "ase.calculators.cp2k",
            "abinit": "ase.calculators.abinit",
        }[str(row["name"])]
        row["ase_module"] = module
        row["ase_importable"] = importlib.util.find_spec(module) is not None
        candidates = executable_candidates[str(row["name"])]
        resolved = None
        for candidate in candidates:
            resolved = shutil.which(candidate)
            if resolved is not None:
                break
        row["executable_candidates"] = list(candidates)
        row["resolved_executable"] = resolved
        row["executable_on_path"] = None if not candidates else resolved is not None
    if as_json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    for row in rows:
        available = row["executable_on_path"]
        executable_state = "n/a" if available is None else "yes" if available else "no"
        print(
            f"{row['name']}: ASE={'yes' if row['ase_importable'] else 'no'}, "
            f"PATH executable={executable_state}; "
            f"{row['notes']}"
        )
    return 0


def _write_template(path: str, *, force: bool) -> int:
    target = Path(path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_CONFIG_TEMPLATE, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    return 0


def _validate_config(path: str) -> int:
    config = RunConfig.from_file(path)
    print(
        f"valid PhoNEB config: backend={config.backend}, "
        f"n_images={config.n_images}, fmax={config.fmax_ev_per_angstrom:g} eV/A, "
        f"cell={config.cell}, fixed_axes={config.fixed_axes}, "
        f"mapping={config.mapping}, cell_interpolation={config.cell_interpolation}"
    )
    return 0


def _prepare_config(path: str) -> int:
    config, report_path = prepare_run(path)
    print(f"prepared calculator-free path: {config.workdir / 'initial-phoneb.traj'}")
    print(f"cell={config.cell}, fixed_axes={config.fixed_axes}")
    print(f"wrote preflight report: {report_path}")
    return 0


def _run_config(path: str, *, full_summary: bool = False, strict: bool = False) -> int:
    """Execute the packaged material runner from an explicit reviewed config."""

    config = RunConfig.from_file(path)
    calculator = config.calculator
    if set(calculator) - {"kind", "symbol", "parameters", "command", "factory_kwargs"}:
        raise ValueError("calculator contains unsupported fields")
    kind = calculator.get("kind")
    symbol = calculator.get("symbol")
    if (kind not in {"ase_class", "factory"} or not isinstance(symbol, str)
            or ":" not in symbol or not all(symbol.split(":", 1))):
        raise ValueError("calculator.kind must be ase_class or factory, with an explicit module:attribute symbol")
    command = calculator.get("command")
    if command is not None and not isinstance(command, str):
        raise ValueError("calculator.command must be a string")
    if config.backend != "ase" and not (command and command.strip()):
        raise ValueError("named DFT backends require an explicit calculator.command")
    factory_kwargs = calculator.get("factory_kwargs", {})
    if set(factory_kwargs) & {"parameters", "command"}:
        raise ValueError("factory_kwargs must not override parameters or command")
    from .material_runner import execute_config

    summary = execute_config(prepare(config), source=Path(path).resolve(), full_summary=full_summary)
    return 3 if strict and not summary["converged"] else 0


def build_parser(prog: str = "phoneb") -> argparse.ArgumentParser:
    config_name = "phoneb.json"
    parser = argparse.ArgumentParser(
        prog=prog,
        epilog="Start with phoneb init to create phoneb.json, then edit the endpoints and calculator settings.",
        description="PhoNEB calculates crystal transition paths with the variable-cell nudged elastic band method.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("demo", help="compare three analytic barriers on a two-atom model")
    backends = subparsers.add_parser(
        "backends", help="list calculator backends and their PhoNEB status"
    )
    backends.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    optimizers = subparsers.add_parser(
        "optimizers", help="list calculator-independent path optimization strategies"
    )
    optimizers.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    doctor = subparsers.add_parser(
        "doctor", help="check optional ASE adapter imports and local executables"
    )
    doctor.add_argument("--backend", help="inspect one backend only")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    init = subparsers.add_parser(
        "init", help="write a minimal, calculator-agnostic run configuration"
    )
    init.add_argument("path", nargs="?", default=config_name)
    init.add_argument("--force", action="store_true", help="replace an existing template")

    validate = subparsers.add_parser(
        "validate-config", help="validate a JSON configuration without launching a calculator"
    )
    validate.add_argument("path", nargs="?", default=config_name)

    prepare = subparsers.add_parser(
        "prepare", help="build a calculator-free initial path and geometry preflight report"
    )
    prepare.add_argument("path", nargs="?", default=config_name)
    run = subparsers.add_parser(
        "run", help="execute a reviewed JSON configuration in the current process (no scheduler submission)"
    )
    run.add_argument("path", nargs="?", default=config_name)
    run.add_argument("--execute", action="store_true", help="acknowledge this may launch external calculators")
    run.add_argument("--strict", action="store_true", help="exit 3 on an unconverged result")
    run.add_argument("--full-summary", action="store_true", help="print full JSON instead of the brief result line")
    return parser


def main(prog: str = "phoneb") -> int:
    parser = build_parser(prog)
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "demo":
            from .demo import main as demo
            demo()
            return 0
        if args.command == "backends":
            return _print_backends(args.json)
        if args.command == "optimizers":
            return _print_optimizers(args.json)
        if args.command == "doctor":
            return _doctor(args.json, args.backend)
        if args.command == "init":
            return _write_template(args.path, force=args.force)
        if args.command == "validate-config":
            return _validate_config(args.path)
        if args.command == "prepare":
            return _prepare_config(args.path)
        if args.command == "run":
            if not args.execute:
                raise ValueError("run requires --execute; use prepare for calculator-free validation")
            return _run_config(args.path, full_summary=args.full_summary, strict=args.strict)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 2
    return 0
