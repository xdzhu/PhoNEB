"""Both spellings accept the same per-image factory, never a shared calculator."""
import numpy as np
import pytest

import phoneb as ph
from phoneb.demo import Pair, example_inputs


@pytest.mark.parametrize("staged", [False, True])
def test_calculator_and_legacy_factory_are_equivalent(tmp_path, staged):
    def run(keyword):
        ref, gamma, images = example_inputs()
        workdir = tmp_path / keyword
        calls = []

        def make_calc(index, atoms, directory):
            assert directory.is_dir()
            calls.append((index, directory.relative_to(workdir)))
            return Pair()

        options = {keyword: make_calc, "cell": "fixed", "workdir": workdir, "fmax": .003}
        if staged:
            result = ph.release(images[::4], ref, gamma, [[3], "all"], **options)
        else:
            result = ph.relax(images[::4], climb=True, **options)
        assert result.converged
        assert len({directory for _, directory in calls}) == (6 if staged else 3)
        return result, calls

    new, new_calls = run("calculator")
    old, old_calls = run("calculator_factory")
    assert new_calls == old_calls
    assert new.stages == old.stages
    assert new.barrier_eV == old.barrier_eV
    for a, b in zip(new.images, old.images):
        np.testing.assert_array_equal(a.positions, b.positions)
        np.testing.assert_array_equal(a.get_forces(), b.get_forces())


@pytest.mark.parametrize("entry", [ph.relax, ph.release])
def test_calculator_errors_precede_directory_and_factory(tmp_path, entry):
    ref, gamma, images = example_inputs()
    args = (images, ref, gamma, ["all"]) if entry is ph.release else (images,)
    workdir = tmp_path / "work"

    def factory(*args):
        pytest.fail("calculator was constructed")

    with pytest.raises(TypeError, match="calculator_factory"):
        entry(*args, cell="fixed", workdir=workdir, calculator=factory, calculator_factory=factory)
    with pytest.raises(TypeError, match="factory"):
        entry(*args, cell="fixed", workdir=workdir, calculator=Pair())
    if entry is ph.release:
        with pytest.raises(TypeError, match="calculator"):
            entry(*args, cell="fixed", workdir=workdir)
    assert not workdir.exists()
    assert all(a.calc is None for a in images)
