# Local strain work and endpoint-only response controls

`phoneb.strain_work.configuration_work` contracts any calculator's ASE energy
gradient convention with an explicit configuration direction. It does not
run DFT, relax structures, select a mode, certify a branch or freeze forecasts.

For ASE row-cell matrix H, fractional positions s and r=sH, let t be an
explicit control parameter. With tensile-positive stress sigma and fixed
external pressure P, the derivative is

```text
d(E+PV)/dt = V (sigma+P I) : [(dH/dt)^T H^-T]
            - sum_i F_i dot [(ds_i/dt) H].
```

The cell term is evaluated at fixed fractional coordinates. Supplying
`fractional_direction` adds only internal-coordinate motion; do not also
include the affine cell displacement there or it is counted twice. Cells
are Angstrom, cell directions Angstrom per unit t, forces eV/Angstrom, and
stress and P eV/Angstrom^3. Outputs are eV per unit t. There is no factor-of-two shear,
mass weighting or PhoNEB cell-scale multiplier in this physical work.
Symmetric full stress tensors are required; convert an ASE Voigt vector
with `ase.stress.voigt_6_to_full_3x3_stress` first.
Use a continuously lifted fractional-coordinate direction with the registered
atom ordering; differences of independently wrapped positions can introduce
spurious jumps. This function does not choose a periodic lift or remap atoms.

For biaxial strain epsilon, fix the open third vector for the local partial
and set dH[0:2]/d epsilon = H[0:2]/(1+epsilon), dH[2]=0. The general matrix
formula also works for oblique or globally rotated cells; simply summing
two chosen Cartesian diagonal stresses does not in general define this
intervention. If the released variables are exactly stationary, this partial
is the envelope derivative of that stationary branch. Finite force/open
traction residuals must instead be reported, not silently set to zero.

```python
import numpy as np
from ase.stress import voigt_6_to_full_3x3_stress
from phoneb.strain_work import configuration_work

dh = np.zeros((3, 3))
dh[:2] = atoms.cell.array[:2] / (1 + epsilon)
work = configuration_work(atoms.cell.array,
    voigt_6_to_full_3x3_stress(atoms.get_stress()), dh)
```

This example assumes an already evaluated atoms object; this function itself
never calls its calculator. At nonzero fixed P use `pressure_eV_A3=P` and
compare enthalpy, not raw energy alone. Varying external P would require an
additional V dP/dt term, which is outside this API.
