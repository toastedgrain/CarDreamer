"""Tests for the CBF recorder: what it saves must be enough to rerun the filter's decisions without CARLA."""

from dataclasses import replace

import numpy as np
import pytest

from wm_pipeline.actions import Action
from wm_pipeline.cbf import CBFSafetyFilter
from wm_pipeline.cbf_trace import TracingFilter, append_episode, filter_inputs, load_trace, plans_known
from wm_pipeline.mock_env import MockCarDreamerEnv
from wm_pipeline.observation import GroundTruthState, TrafficEntry
from wm_pipeline.runner import run_episode
from wm_pipeline.tests.test_cbf import ACCELERATE, ACTIONS, BRAKE, MODEL, car, line, straight_route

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
            planned = replace(car(8, 6.0, -15.0 + t, yaw_deg=90.0, speed=10.0), paths=(line((6.0, -12.0), (6.0, 0.0), (40.0, 0.0)),))
            see(tracing, t, ACCELERATE, 3.0 + 0.1 * speed * t, speed, (*WALL, crossing, planned))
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


def test_the_planned_paths_are_saved_and_old_recordings_without_them_still_load():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    paths = (line((6.0, -12.0), (6.0, 0.0)), line((6.0, -12.0), (9.0, -12.0)))
    see(tracing, 0, ACCELERATE, 0.0, 5.0, (replace(car(8, 6.0, -15.0), paths=paths), car(9, 30.0, 0.0)))
    row, episode = tracing.rows[0], {"discrete_acc": ACTIONS.discrete_acc, "discrete_steer": ACTIONS.discrete_steer}
    _, gt, _ = filter_inputs(episode, row)
    assert [len(c.paths) for c in gt.others] == [2, 0]
    for saved, path in zip(gt.others[0].paths, paths):
        np.testing.assert_allclose(saved, path, atol=1e-2)
    del row["paths"]
    _, gt, _ = filter_inputs(episode, row)
    assert [c.paths for c in gt.others] == [(), ()]


def test_the_traffic_entry_is_saved():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    lane = line((0.0, -100.0), (0.0, 50.0))
    gt = GroundTruthState(0, car(0, 0.0, 0.0), (), entry=TrafficEntry(car=car(-1, 0.0, -100.0, yaw_deg=90.0, paths=(lane,)), min_gap=6.0))
    tracing(Action.from_index(ACCELERATE, ACTIONS), gt, straight_route(0.0))
    episode = {"discrete_acc": ACTIONS.discrete_acc, "discrete_steer": ACTIONS.discrete_steer}
    _, again, _ = filter_inputs(episode, tracing.rows[0])
    assert again.entry.min_gap == 6.0
    np.testing.assert_allclose(again.entry.car.polygon, gt.entry.car.polygon, atol=1e-4)
    np.testing.assert_allclose(again.entry.car.paths[0], lane, atol=1e-2)
    del tracing.rows[0]["entry"]
    assert filter_inputs(episode, tracing.rows[0])[1].entry is None  # older recordings


def test_counts_how_often_the_other_cars_plans_were_known():
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=False)
    with_plan = replace(car(8, 6.0, -15.0), paths=(line((6.0, -12.0), (6.0, 0.0)),))
    for t, others in enumerate([(), (car(8, 6.0, -15.0),), (with_plan, car(9, 30.0, 0.0)), (with_plan,)]):
        see(tracing, t, ACCELERATE, 0.0, 5.0, others)
    assert plans_known(tracing.rows) == (2, 4)  # of 4 times a car was seen, its plan was known 2 times


def test_records_a_whole_episode_in_the_pipeline(encoder, planner):
    tracing = TracingFilter(CBFSafetyFilter(MODEL), shadow=True)
    log = run_episode(MockCarDreamerEnv(seed=0, episode_length=15), encoder, planner, safety_filter=tracing)
    assert log.n_filtered == 0 and [row["t"] for row in tracing.rows] == list(range(15))
    assert [row["nominal"] for row in tracing.rows] == [step.u_nom.index for step in log.steps]
    assert len(tracing.rows[0]["others"]) == len(log.steps[0].gt.others)
