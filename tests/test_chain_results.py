"""Read complete ASE chains for analysis or calculator-free recovery."""
import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from phoneb import path, phonon_path_work
from phoneb.demo import example_inputs


def _frames():
    ref, modes, images = example_inputs()
    frames = images[::4]
    for i, image in enumerate(frames):
        image.set_cell([12, 12, 12 + i], scale_atoms=True)
        image.calc = SinglePointCalculator(
            image, energy=float(i), forces=np.full((2, 3), i), stress=np.full(6, i))
    return ref, modes, frames


def test_complete_chains_with_and_without_results(tmp_path):
    ref, modes, frames = _frames()
    file = tmp_path / "steps.traj"
    write(file, frames[::-1] + frames + frames[:1])
    for step, expected in [(0, frames[::-1]), (-2, frames[::-1]), (1, frames), (-1, frames)]:
        chain = path.read_chain_with_results(file, n_images=3, step=step)
        restart = path.read_chain_trajectory(file, n_images=3, step=step)
        assert chain == restart == expected
        assert all(image.calc is None for image in restart)
        for image, original in zip(chain, expected):
            assert isinstance(image.calc, SinglePointCalculator)
            for key in ("energy", "forces", "stress"):
                np.testing.assert_array_equal(image.calc.results[key], original.calc.results[key])
    assert phonon_path_work(chain, ref, modes)["enthalpy_eV"] == [0, 1, 2]
    chain[1].positions[0, 0] += 0.01
    with pytest.raises(ValueError, match="matching cached"):
        phonon_path_work(chain, ref, modes)


@pytest.mark.parametrize("missing", ["energy", "forces", "stress", "all"])
def test_reader_never_fills_in_missing_results(tmp_path, missing):
    ref, modes, frames = _frames()
    if missing == "all":
        frames[1].calc = None
    else:
        del frames[1].calc.results[missing]
    file = tmp_path / "partial.traj"
    write(file, frames)
    chain = path.read_chain_with_results(file, n_images=3)
    if missing == "all":
        assert chain[1].calc is None
    else:
        assert missing not in chain[1].calc.results
    with pytest.raises(ValueError, match="cached|stress"):
        phonon_path_work(chain, ref, modes)


def test_both_readers_agree_on_incomplete_chains_and_step_bounds(tmp_path):
    file = tmp_path / "short.traj"
    write(file, _frames()[2])
    for reader in (path.read_chain_trajectory, path.read_chain_with_results):
        with pytest.raises(ValueError, match="at least 2"):
            reader(file, n_images=1)
        with pytest.raises(ValueError, match="No complete"):
            reader(file, n_images=4)
        for step in (1, -2):
            with pytest.raises(IndexError, match="1 complete"):
                reader(file, n_images=3, step=step)


def test_non_integer_step_keeps_historical_slice_error(tmp_path):
    file = tmp_path / "steps.traj"
    write(file, _frames()[2])
    for reader in (path.read_chain_trajectory, path.read_chain_with_results):
        for step in (0.5, np.nan):
            with pytest.raises(TypeError):
                reader(file, n_images=3, step=step)
