"""Public run_vcneb behavior on interruption, rejection and restart."""
import json

import numpy as np
import pytest
from ase.io import read
from ase.io.trajectory import Trajectory

from phoneb import core
from phoneb.demo import Pair, example_inputs
from phoneb.step_control import CandidateStepRejected


def fixed_band():
    images = example_inputs()[2][::4]
    for image in images:
        image.calc = Pair()
    return images


def run(images, *, trajectory=None, **options):
    return core.run_vcneb(
        images, cell_mask=np.zeros((3, 3)), logfile=None, trajectory=trajectory, **options,
    )


def test_append_snapshots_and_ignore_incomplete_tail(tmp_path):
    images = fixed_band()
    trajectory = tmp_path / "band.traj"
    kwargs = dict(steps=1, trajectory=trajectory, snapshot_dir=tmp_path, trajectory_mode="a")
    run(images, snapshot_start=7, **kwargs)
    (tmp_path / "step_0011").mkdir()
    (tmp_path / "chain_step_notanumber.traj").touch()
    run(images, **kwargs)
    assert sorted(p.name for p in tmp_path.glob("chain_step_0*.traj")) == [
        "chain_step_0007.traj", "chain_step_0008.traj", "chain_step_0012.traj", "chain_step_0013.traj",
    ]
    assert (tmp_path / "step_0013" / "POSCAR_01").is_file()
    with Trajectory(trajectory, "a") as writer:
        writer.write(images[0])
    latest = core.read_chain_trajectory(trajectory, n_images=3)
    original = read(tmp_path / "chain_step_0013.traj", index=":")
    for actual, expected in zip(latest, original):
        np.testing.assert_array_equal(actual.positions, expected.positions)
    with pytest.raises(IndexError, match="4 complete"):
        core.read_chain_trajectory(trajectory, n_images=3, step=4)


def test_candidate_rejection_rolls_back_before_evaluation(tmp_path):
    images = fixed_band()
    original = images[1].positions.copy()
    report = tmp_path / "failed.json"

    def reject_change(candidates):
        if not np.allclose(candidates[1].positions, original, rtol=0, atol=1e-10):
            raise CandidateStepRejected("trial outside domain", details=[{"image": 1}])

    with pytest.raises(CandidateStepRejected, match="outside domain"):
        run(images, steps=1, candidate_validator=reject_change, candidate_step_retries=1,
            candidate_step_manifest=tmp_path / "events.jsonl", failure_report=report)
    np.testing.assert_array_equal(images[1].positions, original)
    data = json.loads(report.read_text())
    assert data["failure_category"] == "candidate_step_rejected"
    assert data["candidate_rejection_details"] == [{"image": 1}]
    assert data["optimizer_steps_completed"] == 0
    assert data["line_search_retries_used"] == 0
    assert [row["event"] for row in data["candidate_step_history"]] == ["rejected", "rejected", "exhausted"]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("recover", [True, False])
def test_line_search_restarts_keep_global_steps_ci_and_history(tmp_path, monkeypatch, recover):
    calls = []
    closed = []
    report = tmp_path / "failure.json"

    class ScriptedSearch:
        """Simulate one successful step before each interruption."""
        def __init__(self, chain, *, logfile, maxstep, stpmax=None):
            self.chain = chain
            self.maxstep = maxstep
            self.stpmax = stpmax
            self.nsteps = 0
            self.observers = []

        def attach(self, observer, interval):
            assert interval == 1
            self.observers.append(observer)

        def run(self, fmax, steps):
            calls.append((self.nsteps, steps, self.chain.climb, self.maxstep, self.stpmax))
            self.nsteps += 1
            for observer in self.observers:
                observer()
            if not recover or self.nsteps < 3:
                raise RuntimeError("LineSearch failed!")

        def close(self):
            closed.append(self.nsteps)

    monkeypatch.setattr(core, "BFGSLineSearch", ScriptedSearch)
    kwargs = dict(optimizer="bfgs-lineSearch", optimizer_kwargs={"maxstep": 0.2},
                  steps=4, climb=True, climb_after=2, line_search_retries=2,
                  snapshot_dir=tmp_path, snapshot_start=5, failure_report=report)
    if recover:
        band, optimizer = run(fixed_band(), **kwargs)
        assert band.climb and optimizer.nsteps == 3
        assert optimizer.line_search_retries_used == 2
        assert not report.exists()
        history = optimizer.line_search_retry_history
    else:
        with pytest.raises(RuntimeError, match="LineSearch failed"):
            run(fixed_band(), **kwargs)
        data = json.loads(report.read_text())
        assert data["optimizer_steps_completed"] == 3
        assert data["line_search_retries_used"] == 2
        assert data["snapshot_steps_written"] == 8
        history = data["line_search_retry_history"]
    assert calls == [(0, 4, False, 0.2, None), (1, 3, False, 0.1, 25.0), (2, 2, True, 0.05, 12.5)]
    assert closed == [1, 2]
    assert [row["failed_step"] for row in history] == [1, 2]
    assert (tmp_path / "chain_step_0007.traj").is_file()


def test_report_write_failure_does_not_hide_calculator_error(tmp_path, monkeypatch):
    failure = RuntimeError("calculator unavailable")
    calls = []

    def interrupted(self, **options):
        calls.append(options)
        raise failure

    monkeypatch.setattr(core.BFGSLineSearch, "run", interrupted)
    with pytest.raises(RuntimeError) as caught:
        run(fixed_band(), optimizer="BFGSLineSearch", line_search_retries=3, failure_report=tmp_path)
    assert caught.value is failure
    assert len(calls) == 1
    assert not list(tmp_path.parent.glob(f".{tmp_path.name}.*.tmp"))
