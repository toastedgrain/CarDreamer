"""Tests for the CBF recorder: what it saves must be enough to rerun the filter's decisions without CARLA."""

import pytest

from wm_pipeline.actions import Action
from wm_pipeline.cbf import CBFSafetyFilter
from wm_pipeline.cbf_trace import TracingFilter, append_episode, filter_inputs, load_trace
from wm_pipeline.mock_env import MockCarDreamerEnv
from wm_pipeline.observation import GroundTruthState
from wm_pipeline.runner import run_episode
from wm_pipeline.tests.test_cbf import ACCELERATE, ACTIONS, BRAKE, MODEL, car, straight_route

pytestmark = pytest.mark.filterwarnings("ignore:.*truncated to dtype int32.*")


def see(filter_, t, nominal, x, speed, others):
    return filter_(Action.from_index(nominal, ACTIONS), GroundTruthState(t, car(0, x, 0.0, speed=speed), others), straight_route(x))


WALL = (car(1, 14.0, 0.0),)  # a stopped car close ahead


def test_without_shadow_the_cbfs_answer_is_executed():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    assert see(tracing, 0, ACCELERATE, 5.0, 5.0, WALL).acc == -2.0
    row = tracing.rows[0]
    assert (row["nominal"], row["executed"]) == (ACCELERATE, row["proposed"]) and row["proposed"] != ACCELERATE
    assert row["status"] in ("changed", "infeasible")


def test_in_shadow_the_policy_drives_and_the_cbfs_answer_is_only_recorded():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=True)
    assert see(tracing, 0, ACCELERATE, 5.0, 5.0, WALL).index == ACCELERATE
    row = tracing.rows[0]
    assert (row["nominal"], row["executed"]) == (ACCELERATE, ACCELERATE) and row["proposed"] != ACCELERATE


def test_in_shadow_the_cbf_remembers_what_was_really_executed():
    shadow = TracingFilter(CBFSafetyFilter(MODEL), shadow=True)
    see(shadow, 0, ACCELERATE, 5.0, 5.0, WALL)  # the CBF would brake, but the policy accelerates
    see(shadow, 1, ACCELERATE, 5.5, 5.1, WALL)
    agreed = TracingFilter(CBFSafetyFilter(MODEL), shadow=True)
    see(agreed, 0, ACCELERATE, 5.0, 5.0, ())  # nothing around: the CBF itself accelerates
    see(agreed, 1, ACCELERATE, 5.5, 5.1, WALL)
    assert shadow.rows[1]["h_car"] == pytest.approx(agreed.rows[1]["h_car"])
    braked = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    see(braked, 0, BRAKE, 5.0, 5.0, WALL)
    see(braked, 1, ACCELERATE, 5.5, 5.1, WALL)
    assert shadow.rows[1]["h_car"] != pytest.approx(braked.rows[1]["h_car"])


def test_a_new_episode_starts_a_new_record():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    for t in (0, 1, 0):
        see(tracing, t, ACCELERATE, 5.0, 5.0, ())
    assert [row["t"] for row in tracing.rows] == [0]


@pytest.mark.parametrize("shadow", [False, True])
def test_a_saved_episode_can_be_rerun_with_the_same_decisions(tmp_path, shadow):
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=shadow)
    path = tmp_path / "trace.jsonl.gz"
    for speed in (5.0, 3.0):  # two episodes, saved one after the other
        for t in range(6):
            crossing = car(7, 20.0 - t, 2.0 - 0.1 * t, yaw_deg=200.0, speed=4.0 + 0.2 * t)
            see(tracing, t, ACCELERATE, 3.0 + 0.1 * speed * t, speed, (*WALL, crossing))
        append_episode(path, tracing, ACTIONS, "is_collision")
    episodes = load_trace(path)
    assert [(e["shadow"], e["reason"], len(e["steps"])) for e in episodes] == [(shadow, "is_collision", 6)] * 2
    for episode in episodes:
        again = TracingFilter(CBFSafetyFilter(MODEL), shadow=shadow)
        for row in episode["steps"]:
            again(*filter_inputs(episode, row))
            for key in ("h_car", "h_road"):
                assert again.rows[-1][key] == pytest.approx(row[key], abs=2e-3)
            assert [again.rows[-1][k] for k in ("t", "status", "proposed", "executed")] == [row[k] for k in ("t", "status", "proposed", "executed")]


def test_records_a_whole_episode_in_the_pipeline(encoder, planner):
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=True)
    log = run_episode(MockCarDreamerEnv(seed=0, episode_length=15), encoder, planner, safety_filter=tracing)
    assert log.n_filtered == 0 and [row["t"] for row in tracing.rows] == list(range(15))
    assert [row["nominal"] for row in tracing.rows] == [step.u_nom.index for step in log.steps]
    assert len(tracing.rows[0]["others"]) == len(log.steps[0].gt.others)
