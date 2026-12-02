"""Tests for fitting the ego model from recorded driving (cbf_calibration.fit_ego_model). No CARLA needed."""

import csv
import math

import numpy as np
import pytest

from wm_pipeline.actions import Action, ActionConfig
from wm_pipeline.cbf_calibration import SETTLE_STEPS, Drive, drive_from_log, fit_ego_model, format_report, load_steps_csv, save_steps_csv
from wm_pipeline.ego_model import EgoModel, EgoState, PedalResponse, SteeringResponse
from wm_pipeline.observation import GroundTruthState, VehicleState
from wm_pipeline.runner import EpisodeLog, StepRecord

DT = 0.1
ACTIONS = ActionConfig(discrete_steer=(-0.6, -0.2, 0.0, 0.2, 0.6))
SMALL = PedalResponse(
    length=3.7, carry=0.3, now={-2.0: -3.5, 0.0: -0.5, 2.0: 0.0}, before={-2.0: -0.5, 0.0: 0.0, 2.0: 1.6}, drag=-0.2
)
BIG = PedalResponse(
    length=4.9, carry=0.5, now={-2.0: -1.5, 0.0: -0.2, 2.0: -0.1}, before={-2.0: -0.5, 0.0: 0.0, 2.0: 1.0}, drag=-0.2
)
STEERING = SteeringResponse(carry=0.5, now=-0.07, before=-0.09)
TRUTH = EgoModel(cars=(SMALL, BIG), steering=STEERING)


def record_drive(pedals, seed, steps=200, noise=0.0, settle=SETTLE_STEPS):
    """One episode of a car that follows TRUTH, with random commands held for 1 to 12 steps. Still for `settle` steps."""
    rng = np.random.default_rng(seed)
    speed, yaw, acc, steer = [], [], [], []
    state = EgoState(speed=0.0, yaw=3.0)  # near +-180 degrees, so the recorded yaw wraps around
    held = 0
    for t in range(steps):
        if held == 0:
            pedal, wheel = float(rng.choice([-2.0, 0.0, 2.0, 2.0])), float(rng.choice(ACTIONS.discrete_steer))
            held = int(rng.integers(1, 13))
        held -= 1
        speed.append(state.speed), yaw.append(state.yaw), acc.append(pedal), steer.append(wheel)
        if t < settle:
            continue  # like the first second after a spawn on CARLA: commands have no effect yet
        state = TRUTH.step(pedals, state, pedal, wheel)
        jolt = rng.normal(0, noise) if noise else 0.0
        state = EgoState(max(state.speed + jolt * DT, 0.0), state.yaw, state.accel + jolt, state.yaw_rate, state.pedal, state.steer)
    return Drive(pedals.length, np.array(speed), np.array(yaw), np.array(acc), np.array(steer))


def drives(n=3, noise=0.0, cars=(SMALL, BIG), steps=200):
    return [record_drive(car, 10 * i + j, steps=steps, noise=noise) for i in range(n) for j, car in enumerate(cars)]


def held(model, pedals, command, speed=6.0, seconds=1.0):
    """Speed after holding a command for a while, starting from coasting."""
    accel, previous = 0.0, 0.0
    for _ in range(int(seconds / DT)):
        speed, accel = model.next_speed(pedals, speed, accel, command, previous)
        previous = command
    return speed


def test_each_cars_response_is_recovered():
    model, _ = fit_ego_model(drives(noise=0.05))
    assert [car.length for car in model.cars] == [3.7, 4.9]
    for truth in (SMALL, BIG):
        fitted = model.pedals(truth.length)
        for command in (-2.0, 0.0, 2.0):
            assert held(model, fitted, command) == pytest.approx(held(TRUTH, truth, command), abs=0.1)
    # Different cars really get different models: braking differs by more than 2 m/s after a second.
    assert held(model, model.pedals(4.9), -2.0) - held(model, model.pedals(3.7), -2.0) > 1.0


def test_the_steering_response_is_recovered():
    model, _ = fit_ego_model(drives(noise=0.05))
    assert model.steering.carry == pytest.approx(0.5, abs=0.06)
    total = (model.steering.now + model.steering.before) / (1 - model.steering.carry)
    assert total == pytest.approx((-0.07 - 0.09) / 0.5, rel=0.03)


def test_without_noise_the_backups_need_almost_no_slack():
    model, report = fit_ego_model(drives())
    for car in model.cars:
        assert 0 <= car.brake_slack < 0.1 and -0.1 < car.go_slack <= 0
    for row in report["cars"]:
        assert row["error"][10] < 0.1  # held-out speed error after 1 s [m/s]


def test_an_unsteady_car_gets_slack_on_the_safe_side():
    model, report = fit_ego_model(drives(n=4, noise=0.6))
    for car in model.cars:
        assert car.brake_slack > 0.05  # expects weaker braking than typical
        assert car.go_slack < -0.05  # expects weaker accelerating than typical
    assert all(row["error"][10] > 0.1 for row in report["cars"])


def test_the_first_second_after_a_spawn_is_ignored():
    # The same driving, but in one copy the car stands still for longer and the commands it ignored were brakes.
    normal = drives()
    poisoned = []
    for drive in normal:
        acc = drive.acc.copy()
        acc[:SETTLE_STEPS] = -2.0
        speed = drive.speed.copy()
        speed[: SETTLE_STEPS - 1] = 5.0  # nonsense speeds that must not reach the fit
        poisoned.append(Drive(drive.length, speed, drive.yaw, acc, drive.steer))
    a, _ = fit_ego_model(normal)
    b, _ = fit_ego_model(poisoned)
    assert held(b, b.pedals(3.7), -2.0) == pytest.approx(held(a, a.pedals(3.7), -2.0), abs=0.05)


def test_too_little_driving_is_refused_and_names_the_car():
    with pytest.raises(ValueError, match="3.70 m.*more episodes"):
        fit_ego_model(drives(steps=40, cars=(SMALL,)))


def test_a_car_seen_in_only_one_episode_is_refused():
    with pytest.raises(ValueError, match="4.90 m.*one episode.*more episodes"):
        fit_ego_model(drives(cars=(SMALL,)) + [record_drive(BIG, 99)])


def test_a_car_whose_brake_does_not_brake_is_refused():
    broken = [Drive(d.length, d.speed, d.yaw, -d.acc, d.steer) for d in drives(cars=(SMALL,))]
    with pytest.raises(ValueError, match="3.70 m.*brak"):
        fit_ego_model(broken)


def test_the_report_names_every_car_and_its_errors():
    _, report = fit_ego_model(drives(noise=0.2))
    text = format_report(report)
    assert "3.70 m" in text and "4.90 m" in text
    assert "held-out" in text and "stops in" in text


# --- recorded episodes to Drives and back ---------------------------------------------------------------------------


def make_log(length, n=6):
    steps = []
    for t in range(n):
        u = Action.from_index(t % 15, ACTIONS)
        l, w = length / 2, 0.9
        polygon = np.array([[l, w], [l, -w], [-l, -w], [-l, w]])
        # The yaw crosses +180 degrees between steps 2 and 3.
        yaw = 178.0 + t if t < 3 else 178.0 + t - 360.0
        ego = VehicleState(actor_id=1, position=np.array([t, 2.0]), yaw_deg=float(yaw), velocity=np.array([0.5 * t, 0.0]), polygon=polygon)
        gt = GroundTruthState(timestep=t, ego=ego, others=())
        steps.append(StepRecord(t=t, gt=gt, u_nom=u, u_safe=u, reward=0.0, done=False, flags={}))
    return EpisodeLog(steps=tuple(steps))


def test_a_drive_is_read_from_an_episode_log_with_unwrapped_yaw():
    drive = drive_from_log(make_log(4.2))
    assert drive.length == pytest.approx(4.2)
    np.testing.assert_allclose(drive.speed, 0.5 * np.arange(6))
    np.testing.assert_allclose(np.diff(drive.yaw), math.radians(1.0))  # no jump of 360 degrees
    assert drive.acc.tolist() == [-2.0] * 5 + [0.0]


def test_the_csv_keeps_what_a_fit_needs(tmp_path):
    logs = [make_log(4.2), make_log(3.7, n=4)]
    save_steps_csv(logs, tmp_path / "steps.csv")
    for log, drive in zip(logs, load_steps_csv(tmp_path / "steps.csv")):
        expected = drive_from_log(log)
        assert drive.length == pytest.approx(expected.length, abs=1e-3)
        for name in ("speed", "yaw", "acc", "steer"):
            np.testing.assert_allclose(getattr(drive, name), getattr(expected, name), atol=1e-4)


def test_a_csv_without_car_lengths_is_refused(tmp_path):
    with (tmp_path / "old.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["episode", "t", "acc", "steer", "speed", "yaw_deg"], [0, 0, 2.0, 0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="length"):
        load_steps_csv(tmp_path / "old.csv")
