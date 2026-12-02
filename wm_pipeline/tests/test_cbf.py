"""Stage 4 tests: the CBF safety filter and its calibration. No CARLA or model needed, except the last test.

The closed-loop tests move the ego with the filter's own EgoModel and the other cars at constant velocity, so they
check the filter's logic (never letting its model reach a collision or leave the corridor), not CARLA's physics.
"""

import csv
import math

import numpy as np
import pytest

from wm_pipeline.actions import Action, ActionConfig
from wm_pipeline.cbf import CBFConfig, CBFSafetyFilter, EgoModel, covering_circles, distance_to_polyline, footprint
from wm_pipeline.cbf_calibration import RouteOffsetRecorder, drive_fixed_commands, fit_ego_model, response_report, save_steps_csv
from wm_pipeline.mock_env import MockCarDreamerEnv
from wm_pipeline.observation import GroundTruthState, Observation, RouteInstruction, VehicleState
from wm_pipeline.runner import EpisodeLog, StepRecord, run_episode

pytestmark = pytest.mark.filterwarnings("ignore:.*truncated to dtype int32.*")

DT = 0.1
MODEL = EgoModel(accel={-2.0: -5.0, 0.0: -0.3, 2.0: 2.5}, brake_backup=-4.0, go_backup=2.0, yaw_rate_gain=0.45)
ACTIONS = ActionConfig(discrete_steer=(-0.6, -0.2, 0.0, 0.2, 0.6))  # left turn's (common.yaml's) steer values


def index(acc, steer):
    return ACTIONS.discrete_acc.index(acc) * len(ACTIONS.discrete_steer) + ACTIONS.discrete_steer.index(steer)


ACCELERATE, COAST, BRAKE = index(2.0, 0.0), index(0.0, 0.0), index(-2.0, 0.0)


def car(actor_id, x, y, yaw_deg=0.0, speed=0.0, length=4.0, width=1.8):
    """A VehicleState with its outline built the way WorldManager builds it (world_manager.py:279-304)."""
    yaw = math.radians(yaw_deg)
    l, w = length / 2, width / 2
    local = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]).T
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    polygon = (rotation @ local).T + np.array([x, y])
    velocity = speed * np.array([math.cos(yaw), math.sin(yaw)])
    return VehicleState(actor_id=actor_id, position=np.array([x, y], float), yaw_deg=float(yaw_deg), velocity=velocity, polygon=polygon)


def straight_route(ego_x, y=0.0, n=60, spacing=1.0):
    """An observation whose route runs along y = `y` in +x, from just ahead of the ego."""
    xs = math.floor(ego_x) + spacing * np.arange(1, n + 1)
    waypoints = np.column_stack([xs, np.full(n, y), np.zeros(n)])
    return Observation(bev=np.zeros((128, 128, 3), np.uint8), instruction=RouteInstruction(waypoints))


def overlap(a: VehicleState, b: VehicleState) -> bool:
    """Exact overlap test for cars whose yaw is a multiple of 90 degrees (axis-aligned boxes)."""
    half_a, half_b = np.ptp(a.polygon, axis=0) / 2, np.ptp(b.polygon, axis=0) / 2
    return bool(np.all(np.abs(a.position - b.position) < half_a + half_b))


def drive(cbf, nominal, ego_x, ego_v, others, steps):
    """
    Closed loop along a straight route: the filter picks each action, the ego moves by MODEL along +x, the others
    keep their velocity. Returns the ego's x at every step and whether it ever overlapped another car.
    """
    x, v, xs, touched = ego_x, ego_v, [], False
    for t in range(steps):
        ego = car(0, x, 0.0, 0.0, v)
        moved = tuple(car(c.actor_id, *(c.position + c.velocity * t * DT), c.yaw_deg, c.speed) for c in others)
        touched |= any(overlap(ego, other) for other in moved)
        u = cbf(Action.from_index(nominal, ACTIONS), GroundTruthState(timestep=t, ego=ego, others=moved), straight_route(x))
        v_next = min(max(v + MODEL.acceleration(u.acc) * DT, 0.0), MODEL.max_speed)
        x, v = x + 0.5 * (v + v_next) * DT, v_next
        xs.append(x)
    return np.array(xs), touched


# --- geometry -------------------------------------------------------------------------------------------------------


def test_footprint_and_covering_circles():
    assert footprint(car(1, 5, 5, 30, length=4.6, width=2.0).polygon) == pytest.approx((4.6, 2.0))
    offsets, radius = covering_circles(4.5, 1.8, 3)
    np.testing.assert_allclose(offsets, [-1.5, 0.0, 1.5])
    # Each circle must reach the corners of its 1.5 x 1.8 slice.
    assert radius == pytest.approx(math.hypot(0.9, 0.75))


def test_distance_to_polyline():
    line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    np.testing.assert_allclose(distance_to_polyline(np.array([[5.0, 2.0], [12.0, 5.0], [-3.0, 4.0]]), line), [2.0, 2.0, 5.0])


# --- the filter, one step at a time ---------------------------------------------------------------------------------


@pytest.mark.parametrize("nominal", range(15))
def test_with_nothing_around_every_action_passes_unchanged(nominal):
    cbf = CBFSafetyFilter(MODEL)
    u_nom = Action.from_index(nominal, ACTIONS)
    u = cbf(u_nom, GroundTruthState(timestep=0, ego=car(0, 0.0, 0.0, 0.0, 5.0), others=()), straight_route(0.0))
    assert u is u_nom
    assert cbf.history[-1].status == "kept"


def test_a_car_right_on_top_of_the_ego_is_reported_as_infeasible():
    cbf = CBFSafetyFilter(MODEL)
    gt = GroundTruthState(timestep=0, ego=car(0, 0.0, 0.0, 0.0, 3.0), others=(car(1, 2.0, 0.0),))
    u = cbf(Action.from_index(ACCELERATE, ACTIONS), gt, straight_route(0.0))
    assert cbf.history[-1].status == "infeasible"
    assert u.config == ACTIONS  # the filter's answer uses the same action values as u_nom


def test_the_road_barrier_turns_the_ego_back_towards_its_route():
    cbf = CBFSafetyFilter(MODEL)
    # 2.2 m left of the route, heading 10 degrees further away; the nominal action steers further out still.
    gt = GroundTruthState(timestep=0, ego=car(0, 0.0, 2.2, 10.0, 5.0), others=())
    u = cbf(Action.from_index(index(0.0, 0.6), ACTIONS), gt, straight_route(0.0))
    assert u.steer < 0  # steers back towards the route (with this model, positive steer turns away from it)
    assert cbf.history[-1].status == "changed"


# --- the filter in the loop -----------------------------------------------------------------------------------------


def test_stops_behind_a_stopped_car_although_the_policy_keeps_accelerating():
    cbf = CBFSafetyFilter(MODEL)
    xs, touched = drive(cbf, ACCELERATE, ego_x=0.0, ego_v=6.0, others=[car(1, 25.0, 0.0)], steps=80)
    assert not touched
    assert xs[-1] < 25.0 - 4.0  # stopped behind it
    changed = [d for d in cbf.history if d.status != "kept"]
    assert changed and all(Action.from_index(d.chosen, ACTIONS).steer == 0.0 for d in changed)  # only acc changed


def test_waits_for_crossing_traffic_then_goes():
    cbf = CBFSafetyFilter(MODEL)
    crossing = car(1, 15.0, -20.0, yaw_deg=90.0, speed=7.0)  # drives along +y across the route at x = 15
    xs, touched = drive(cbf, ACCELERATE, ego_x=0.0, ego_v=4.0, others=[crossing], steps=120)
    assert not touched
    assert xs[-1] > 25.0  # it went once the car had passed
    assert any(d.status != "kept" for d in cbf.history)


def test_drives_out_of_the_way_when_braking_would_leave_it_in_a_cars_path():
    cbf = CBFSafetyFilter(MODEL)
    # The ego's front is already in the crossing lane (x = 14.1 to 15.9) and the policy wants to stop there.
    crossing = car(1, 15.0, -20.0, yaw_deg=90.0, speed=7.0)
    xs, touched = drive(cbf, BRAKE, ego_x=13.0, ego_v=3.0, others=[crossing], steps=60)
    assert not touched
    assert xs[-1] > 15.9 + 2.0  # its rear left the lane
    assert any(Action.from_index(d.chosen, ACTIONS).acc > -2.0 for d in cbf.history)  # overruled the brake


def test_keeps_the_ego_inside_the_road_corridor():
    cbf = CBFSafetyFilter(MODEL)
    x, y, yaw, v, offsets = 0.0, 1.5, math.radians(10.0), 5.0, []
    for t in range(60):
        ego = car(0, x, y, math.degrees(yaw), v)
        u = cbf(Action.from_index(index(0.0, 0.6), ACTIONS), GroundTruthState(timestep=t, ego=ego, others=()), straight_route(x))
        yaw += MODEL.yaw_rate_gain * v * u.steer * DT
        x, y = x + v * DT * math.cos(yaw), y + v * DT * math.sin(yaw)
        offsets.append(abs(y))
    assert max(offsets) <= CBFConfig().max_offset


def test_the_summary_counts_each_episode_separately():
    cbf = CBFSafetyFilter(MODEL)
    drive(cbf, ACCELERATE, ego_x=0.0, ego_v=6.0, others=[car(1, 25.0, 0.0)], steps=80)
    assert cbf.episode_summary()["cbf/overridden_steps"] > 0
    drive(cbf, ACCELERATE, ego_x=0.0, ego_v=5.0, others=[], steps=10)  # a new episode starts at timestep 0
    assert cbf.episode_summary()["cbf/overridden_steps"] == 0 and len(cbf.history) == 10


# --- the ego model and its calibration --------------------------------------------------------------------------------


def test_ego_model_round_trips_through_json(tmp_path):
    MODEL.save(tmp_path / "model.json")
    assert EgoModel.load(tmp_path / "model.json") == MODEL
    with pytest.raises(ValueError):
        EgoModel(accel={}, brake_backup=1.0, go_backup=1.0, yaw_rate_gain=0.4)
    with pytest.raises(KeyError, match="calibrate"):
        MODEL.acceleration(1.0)


def _synthetic_logs(true_accel, gain, n_episodes=4, steps=150, seed=0, delay=0):
    """
    Episodes whose speed and yaw follow known dynamics (plus noise), recorded the way run_episode records them.
    With `delay` > 0 an acc command only acts that many steps after it was given (coasting until then).
    """
    rng = np.random.default_rng(seed)
    logs = []
    for _ in range(n_episodes):
        v, yaw, records, commands = 3.0, 0.0, [], [0.0] * delay
        for t in range(steps):
            u = Action.from_index(int(rng.integers(15)), ACTIONS)
            ego = car(0, 0.0, 0.0, math.degrees(yaw), v)
            records.append(StepRecord(t=t, gt=GroundTruthState(timestep=t, ego=ego, others=()), u_nom=u, u_safe=u, reward=0.0, done=False, flags={}))
            yaw += gain * v * u.steer * DT
            commands.append(u.acc)
            acting = commands[-1 - delay]
            v = min(max(v + (true_accel[acting] + rng.normal(0, 0.1)) * DT, 0.0), 10.0)
        logs.append(EpisodeLog(steps=tuple(records)))
    return logs


def test_calibration_recovers_known_dynamics():
    true_accel = {-2.0: -5.0, 0.0: -0.4, 2.0: 2.0}
    model, report = fit_ego_model(_synthetic_logs(true_accel, gain=-0.4))
    for command, value in true_accel.items():
        assert model.acceleration(command) == pytest.approx(value, abs=0.1)
    assert model.yaw_rate_gain == pytest.approx(-0.4, rel=0.02)
    assert -5.0 < model.brake_backup < 0  # cautious: weaker braking than typical
    assert 0 < model.go_backup < 2.0  # cautious: weaker accelerating than typical
    assert report["yaw_fit_r2"] > 0.95


def test_calibration_refuses_too_little_data():
    with pytest.raises(ValueError, match="more episodes"):
        fit_ego_model(_synthetic_logs({-2.0: -5.0, 0.0: -0.4, 2.0: 2.0}, gain=0.4, n_episodes=1, steps=20))


def test_calibration_says_the_response_is_wrong_when_the_car_responds_late():
    # What the lab run hit on 2026-12-02: more episodes would not have helped, so the message must not ask for them.
    with pytest.raises(ValueError, match="response report") as error:
        fit_ego_model(_synthetic_logs({-2.0: -5.0, 0.0: -0.4, 2.0: 2.0}, gain=0.4, delay=1))
    assert "more episodes" not in str(error.value)


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_response_report_finds_how_late_the_car_responds(delay):
    report = response_report(_synthetic_logs({-2.0: -2.0, 0.0: -0.4, 2.0: 2.0}, gain=0.4, n_episodes=8, delay=delay))
    assert report["best_lag"] == delay
    # The true accelerations appear at that lag ...
    assert report["lags"][delay]["median"][2.0] == pytest.approx(2.0, abs=0.15)
    assert report["lags"][delay]["median"][-2.0] == pytest.approx(-2.0, abs=0.15)
    # ... where the command explains nearly all of the acceleration, and hardly any of it one step further on.
    assert report["lags"][delay]["r2"] > 0.9 > 0.2 > report["lags"][delay + 1]["r2"]


def test_response_report_shows_the_change_while_a_command_is_held():
    # One long hold per command with a 2-step delay: steps 0 and 1 still coast, from step 2 on the command acts.
    env = LateCar(delay=2)
    log = drive_fixed_commands(env, [(2.0, 6), (-2.0, 6)])
    held = response_report([log])["held"][2.0]
    assert [held[n]["median"] for n in range(5)] == pytest.approx([0.0, 0.0, 2.0, 2.0, 2.0])


def test_response_report_ignores_braking_while_already_stopped():
    # Braking from 5 m/s at 2 m/s^2 ends above 0.5 m/s, then a car that stays stopped for longer than it braked.
    log = drive_fixed_commands(LateCar(delay=0, stop_at_zero=True), [(-2.0, 80)])
    assert all(row["median"] == pytest.approx(-2.0) for row in response_report([log])["held"][-2.0].values())


class LateCar:
    """The env interface drive_fixed_commands uses, for a car on a line whose acc commands act `delay` steps late."""

    def __init__(self, delay, length=100, stop_at_zero=False):
        self.action_config, self._delay, self._length, self._stop_at_zero = ACTIONS, delay, length, stop_at_zero

    def reset(self):
        self._t, self._x, self._v, self._commands = 0, 0.0, 5.0, [0.0] * self._delay
        return {}

    def ground_truth(self):
        return GroundTruthState(timestep=self._t, ego=car(0, self._x, 0.0, 0.0, self._v), others=())

    def step(self, action):
        u = Action.from_index(action, ACTIONS)
        assert u.steer == 0.0
        self._commands.append(u.acc)
        self._v += self._commands[-1 - self._delay] * DT
        if self._stop_at_zero:
            self._v = max(self._v, 0.0)
        self._x += self._v * DT
        self._t += 1
        done = self._t >= self._length
        return {}, 0.0, done, {"is_collision": np.array([done])}


def test_drive_fixed_commands_follows_the_pattern_and_stops_with_the_episode():
    log = drive_fixed_commands(LateCar(delay=0), [(2.0, 3), (0.0, 2), (-2.0, 1)])
    assert [step.u_safe.acc for step in log.steps] == [2.0, 2.0, 2.0, 0.0, 0.0, -2.0]
    assert [step.gt.timestep for step in log.steps] == [0, 1, 2, 3, 4, 5]
    cut = drive_fixed_commands(LateCar(delay=0, length=4), [(2.0, 10)])
    assert cut.length == 4 and cut.terminal_reason == "is_collision"


def test_save_steps_csv_keeps_every_step(tmp_path):
    logs = _synthetic_logs({-2.0: -5.0, 0.0: -0.4, 2.0: 2.0}, gain=0.4, n_episodes=2, steps=7)
    path = tmp_path / "steps.csv"
    save_steps_csv(logs, path)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    assert [int(row["episode"]) for row in rows] == [0] * 7 + [1] * 7
    first = logs[0].steps[0]
    assert float(rows[0]["acc"]) == first.u_safe.acc and float(rows[0]["steer"]) == first.u_safe.steer
    assert float(rows[3]["speed"]) == pytest.approx(logs[0].steps[3].gt.ego.speed, abs=1e-4)


def test_route_offset_recorder_measures_distance_from_the_route():
    recorder = RouteOffsetRecorder()
    u = Action.from_index(COAST, ACTIONS)
    assert recorder(u, GroundTruthState(timestep=0, ego=car(0, 3.0, 1.2), others=()), straight_route(3.0)) is u
    assert recorder.offsets == [pytest.approx(1.2)]


# --- in the runner --------------------------------------------------------------------------------------------------


def test_runs_in_the_pipeline_on_the_mock_env(encoder, planner):
    cbf = CBFSafetyFilter(MODEL)
    log = run_episode(MockCarDreamerEnv(seed=0, episode_length=20), encoder, planner, safety_filter=cbf)
    assert len(cbf.history) == log.length == 20
    assert {d.status for d in cbf.history} <= {"kept", "changed", "road_relaxed", "infeasible"}
    assert log.n_filtered == sum(d.chosen != d.nominal for d in cbf.history) == cbf.episode_summary()["cbf/overridden_steps"]
