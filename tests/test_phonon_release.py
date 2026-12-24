"""Analytical barriers and an independent ASE CI band for nested releases."""
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.mep import NEB
from ase.optimize import FIRE
from phoneb import GammaModes, phonon_subspace, run_phonon_release


def model():
    # Two equal masses, optical coordinates are relative displacements / sqrt(2).
    ref = Atoms("H2", positions=[[3,5,5], [8,5,5]], masses=[1,1], cell=[12]*3, pbc=True)
    modes = GammaModes([1.,1.], np.zeros(6), [0,0,0,-150,200,400],
                       np.kron([[1,1],[1,-1]],np.eye(3))/np.sqrt(2),False)
    band = []
    for x in np.linspace(-1,1,9):
        a = ref.copy()
        a.positions[:,0] += [x/np.sqrt(2), -x/np.sqrt(2)]
        band.append(a)
    return ref, modes, band


def potential(q):
    x,y,z = q
    b = 1-x*x
    return b*b + 2*(y-.3*b)**2 + 3*(z+.2*b)**2


class Pair(Calculator):
    implemented_properties = ["energy","forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        p = atoms.positions
        # Independent numerical Cartesian derivatives.
        def energy(r):
            return potential((r[0]-r[1]+[5.,0.,0.])/np.sqrt(2))
        h = 1e-5
        force = [(energy(p-d)-energy(p+d))/(2*h) for d in (np.eye(6)*h).reshape(6,2,3)]
        self.results = dict(energy=energy(p), forces=np.reshape(force,(2,3)))


def run(stages, **kw):
    ref, modes, band = model()
    return run_phonon_release(band,ref,modes,stages,variable_cell=False,
                              calculator_factory=lambda *_: Pair(), pre_fmax=.04, fmax=.003,
                              steps=200, pre_steps=100, **kw)


def test_nested_barriers_and_ase(tmp_path):
    records, bands = run([[3],[3,4],None],workdir=tmp_path)
    # At x=0 the minimum in each released coordinate is known by inspection.
    assert [r["forward_eV"] for r in records] == pytest.approx([1.30,1.12,1.],abs=.002)
    assert [r["drop_eV"] for r in records[1:]] == pytest.approx([.18,.12],abs=.002)
    other, _ = run([[],[5],None],complete_endpoint=True)
    assert [r["forward_eV"] for r in other] == pytest.approx([1.30,1.18,1.],abs=.002)
    assert other[0]["endpoint_completed"]
    ref, modes, band = model()
    for a in band:
        a.calc = Pair()
    neb = NEB(band, climb=True, k=.2, method="improvedtangent")
    assert FIRE(neb,logfile=None).run(fmax=.003, steps=250)
    barrier = max(a.get_potential_energy() for a in band)-band[0].get_potential_energy()
    assert records[-1]["forward_eV"] == pytest.approx(barrier,abs=.002)
    for ends in bands:
        for j in (0,-1):
            np.testing.assert_allclose(ends[j].positions,band[j].positions,atol=1e-12)


def test_spaces_mass_reference_cell_and_multiplet():
    ref,modes,band = model()
    with pytest.raises(ValueError, match="endpoint outside"):
        phonon_subspace(band,ref,modes,[4],variable_cell=False)
    with pytest.raises(ValueError, match="nested"):
        run([[3,4],[3]])
    ref.set_masses([1,4])
    ref.set_cell([[12,0,0],[2,13,0],[0,0,10]],scale_atoms=True)
    for a in band:
        a.set_masses([1,4])
    band[-1].set_cell([12,12,12.5],scale_atoms=True)
    v = np.kron([[1,2],[2,-1]],np.eye(3))/np.sqrt(5)
    def space(v, selected):
        m = GammaModes([1,4], np.zeros(6),[0,0,0,10,10,20],v,False)
        return phonon_subspace(band,ref,m,selected,variable_cell=True)
    with pytest.raises(ValueError,match="degenerate"):
        space(v,[3])
    kw, info = space(v,[3,4])
    assert info["internal_rank"] == 2 and info["cell_rank"] == 9
    def projector(kw):
        u = np.linalg.qr(kw["mode_basis"])[0]
        return u@u.T
    rot = v.copy()
    rot[:,3:5] = v[:,3:5] @ np.array([[.6,.8],[-.8,.6]])
    np.testing.assert_allclose(projector(kw),projector(space(rot,[3,4])[0]),atol=1e-12)
    # A single polar mode along the skew reference y axis in fractional space.
    m = GammaModes([1,4],np.zeros(6),[0,0,0,10,11,20],v,False)
    band[-1].set_scaled_positions(band[0].get_scaled_positions())
    kw,info = phonon_subspace(band,ref,m,[4],variable_cell=True)
    vec = np.r_[4*np.array([-2.,12.,0.]),[2.,-12.,0.],np.zeros(9)]
    np.testing.assert_allclose(projector(kw)@vec,vec,atol=1e-11)


def test_nonconverged_stage_stops(tmp_path):
    with pytest.raises(RuntimeError,match="stage 0 ordinary"):
        run_phonon_release(model()[2],model()[0],model()[1],[[3,4],None],
                           variable_cell=False,calculator_factory=lambda *_: Pair(),
                           pre_steps=0,workdir=tmp_path)
    assert not (tmp_path/"stage_0/summary.json").exists()
    assert not (tmp_path/"stage_1").exists()


def test_cell_release_with_ase_stress_and_concurrent_images():
    from phoneb import ThreadedCalculatorExecutor
    from ase.calculators.fd import FiniteDifferenceCalculator

    class Energy(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            q = atoms.get_scaled_positions(wrap=False)
            xyz = ((q[0]-q[1])*12 + [5.,0.,0.])/np.sqrt(2)
            # A free lattice coordinate has its minimum at +0.10 at the peak.
            z = atoms.cell[0,0] - 12
            self.results = dict(energy=potential(xyz) + (z-.10*(1.-xyz[0]**2))**2)

    ref, modes, band = model()
    records, bands = run_phonon_release(
        band[::2],ref,modes,[[3], [3,4],None],variable_cell=True, cell_scale=12.,
        calculator_factory=lambda *_: FiniteDifferenceCalculator(
            Energy(),eps_disp=1.e-5,eps_strain=1.e-6,force_consistent=False),
        pre_fmax=.05, fmax=.005, steps=150, pre_steps=100,
        image_executor=ThreadedCalculatorExecutor(max_workers=3))
    assert [r["forward_eV"] for r in records] == pytest.approx([1.30,1.12,1.],abs=.002)
    for r, images in zip(records,bands):
        assert images[r["peak_index"]].cell[0,0] == pytest.approx(12.10,abs=.004)
        assert np.isfinite(images[2].get_stress()).all()
