"""File-backed image factories receive the same layouts as in 0.1."""
import pytest
from ase.io import write

from phoneb import abacus, backends, qe
from phoneb.demo import Pair, example_inputs


@pytest.mark.parametrize("attach, pattern, filename", [
    (backends.attach_image_calculators, "image_{:04d}", "structure.start.vasp"),
    (abacus.attach_abacus_calculators, "{:02d}", "STRU.start.vasp"),
    (qe.attach_qe_calculators, "{:02d}", "POSCAR.start"),
])
def test_snapshot_precedes_factory_even_on_failure(tmp_path, attach, pattern, filename):
    images = example_inputs()[2][::4]
    root = tmp_path / "job"
    calls = []

    def factory(index, atoms, directory):
        assert atoms is images[index]
        assert directory == root / pattern.format(index)
        expected = tmp_path / "expected.vasp"
        write(expected, atoms, format="vasp", direct=True, vasp5=True)
        assert (directory / filename).read_bytes() == expected.read_bytes()
        calls.append(index)
        if index == 1:
            raise RuntimeError("factory failed")
        return Pair()

    with pytest.raises(RuntimeError, match="factory failed"):
        attach(images, workdir=root, factory=factory)
    assert calls == [0, 1]
    assert isinstance(images[0].calc, Pair)
    assert images[1].calc is images[2].calc is None
    assert not (root / pattern.format(2)).exists()


def test_custom_snapshot_name_and_endpoints(tmp_path):
    images = example_inputs()[2][::4]
    backends.attach_image_calculators(
        images, factory=lambda *_: Pair(), workdir=tmp_path, structure_filename="start.vasp")
    assert len({id(image.calc) for image in images}) == 3
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.vasp")) == [
        "image_0000/start.vasp", "image_0001/start.vasp", "image_0002/start.vasp"]
    assert abacus.CalculatorFactory == qe.CalculatorFactory == backends.CalculatorFactory
