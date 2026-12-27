"""Al vacancy hop with VASP. Run without arguments to preview the geometry."""
from pathlib import Path

from phoneb import calculators

from al_vacancy import options, preview, run


def main(argv=None):
    parser = options("vasp")
    parser.add_argument("--inputs", type=Path, help="folder with INCAR, KPOINTS and Al POTCAR")
    args = parser.parse_args(argv)
    if not args.execute:
        return preview()
    if not args.command or not args.inputs:
        parser.error("--execute requires --command and --inputs")
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        file = args.inputs / name
        if not file.is_file() or not file.stat().st_size:
            parser.error(f"Missing or empty VASP input {file}")

    calculator = calculators.vasp(
        source_dir=args.inputs,
        command=args.command,
        parameters={"pp": "pbe", "encut": 400.0, "ediff": 1e-7},
    )
    return run(calculator, args.workdir)


if __name__ == "__main__":
    main()
