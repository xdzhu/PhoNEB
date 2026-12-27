"""Al vacancy hop with plane-wave ABACUS. Run without arguments for a preview."""
from pathlib import Path

from phoneb import calculators

from al_vacancy import options, preview, run


def main(argv=None):
    parser = options("abacus")
    parser.add_argument("--pseudo", type=Path, help="path to a PBE Al UPF file")
    args = parser.parse_args(argv)
    if not args.execute:
        return preview()
    if not args.command or not args.pseudo:
        parser.error("--execute requires --command and --pseudo")
    pseudo = args.pseudo.resolve()
    if not pseudo.is_file() or not pseudo.stat().st_size:
        parser.error(f"Missing or empty Al pseudopotential {pseudo}")

    calculator = calculators.abacus(
        command=args.command,
        parameters={
            "calculation": "scf",
            "basis_type": "pw",
            "basis": {},  # Skip the adapter's default orbital lookup for plane waves.
            "dft_functional": "pbe",
            "ks_solver": "cg",
            "ecutwfc": 80,  # Ry
            "scf_thr": 1e-8,
            "scf_nmax": 100,
            "symmetry": 0,
            "smearing_method": "gaussian",
            "smearing_sigma": 0.01,  # Ry
            "kpts": (4, 4, 4),
            "pseudo_dir": str(pseudo.parent),
            "pp": {"Al": pseudo.name},
        },
    )
    return run(calculator, args.workdir)


if __name__ == "__main__":
    main()
