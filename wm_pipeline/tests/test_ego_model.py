"""Tests for ego_model.py: how the ego answers commands late and gradually, and how the model is saved. No CARLA."""

import math

import numpy as np
import pytest

from wm_pipeline.ego_model import EgoModel, EgoState, PedalResponse, SteeringResponse

# Brake settles at (-2 - 2) / (1 - 0.5) = -8 m/s^2 and go at (0.2 + 1.3) / (1 - 0.5) = 3 m/s^2, both half a step late.
PEDALS = PedalResponse(
    length=4.0, carry=0.5, now={-2.0: -2.0, 0.0: -0.2, 2.0: 0.2}, before={-2.0: -2.0, 0.0: 0.0, 2.0: 1.3}, drag=0.0, brake_slack=1.0, go_slack=-0.5
)
STEERING = SteeringResponse(carry=0.5, now=0.1, before=0.125)  # settles at (0.1 + 0.125) / (1 - 0.5) = 0.45
MODEL = EgoModel(cars=(PEDALS,), steering=STEERING)


def test_a_new_command_acts_partly_now_and_partly_one_step_later():
    # Coasting at a steady -0.4 m/s^2, then braking: one step to the next, the braking builds up towards -8.
    accel, seen = -0.4, []
    previous = 0.0
    for _ in range(12):
        accel = PEDALS.acceleration(5.0, accel, -2.0, previous)
        previous = -2.0
        seen.append(accel)
    assert seen[0] == pytest.approx(0.5 * -0.4 - 2.0)  # the first step: only the immediate part
    assert seen[1] == pytest.approx(0.5 * seen[0] - 2.0 - 2.0)
    assert seen == sorted(seen, reverse=True) and seen[-1] == pytest.approx(-8.0, abs=0.01)


def test_drag_grows_with_speed():
    pedals = PedalResponse(length=4.0, carry=0.5, now=PEDALS.now, before=PEDALS.before, drag=-0.3)
    assert pedals.acceleration(5.0, 0.0, 2.0, 2.0) == pytest.approx(0.2 + 1.3 - 1.5)


def test_next_speed_stops_at_zero_and_remembers_what_really_happened():
    speed, accel = MODEL.next_speed(PEDALS, speed=0.1, accel=-6.0, command=-2.0, previous_command=-2.0)
    assert speed == 0.0
    assert accel == pytest.approx(-1.0)  # 0.1 m/s lost in 0.1 s, not the -7 m/s^2 the brakes asked for


def test_slack_weakens_the_predicted_change_without_building_up():
    # With slack s, the speed after n steps differs by exactly s * n * dt from the prediction without it.
    def after(slack, n=10):
        speed, accel = 9.0, 0.0
        for _ in range(n):
            speed, accel = MODEL.next_speed(PEDALS, speed, accel, 0.0, 0.0, slack=slack)
        return speed

    assert after(0.7) - after(0.0) == pytest.approx(0.7)


def test_travel_matches_stepping_the_speed():
    distances = MODEL.travel(PEDALS, speed=6.0, accel=1.0, previous_command=2.0, command=-2.0, n_steps=20, slack=1.0)
    speed, accel, previous, total = 6.0, 1.0, 2.0, 0.0
    assert distances[0] == 0.0 and len(distances) == 21
    for k in range(20):
        new_speed, accel = MODEL.next_speed(PEDALS, speed, accel, -2.0, previous, slack=1.0)
        total += 0.5 * (speed + new_speed) * MODEL.dt
        assert distances[k + 1] == pytest.approx(total)
        speed, previous = new_speed, -2.0
    assert speed == 0.0  # it did stop, and stays stopped


def test_the_backup_commands_are_the_strongest_brake_and_go():
    assert PEDALS.brake == -2.0 and PEDALS.go == 2.0


def test_step_turns_late_and_gradually():
    state = EgoState(speed=4.0, accel=0.0, pedal=0.0, yaw=0.0, yaw_rate=0.0, steer=0.0)
    first = MODEL.step(PEDALS, state, pedal=0.0, steer=0.6)
    assert first.yaw_rate == pytest.approx(0.1 * 4.0 * 0.6)  # only the immediate part
    assert first.yaw == pytest.approx(first.yaw_rate * 0.1)
    assert (first.pedal, first.steer) == (0.0, 0.6)
    second = MODEL.step(PEDALS, first, pedal=0.0, steer=0.0)  # straightened, but still turning
    assert second.yaw_rate == pytest.approx(0.5 * first.yaw_rate + 0.125 * first.speed * 0.6)


def test_each_car_is_found_by_its_length():
    other = PedalResponse(length=4.9, carry=0.2, now=PEDALS.now, before=PEDALS.before, drag=0.0)
    model = EgoModel(cars=(PEDALS, other), steering=STEERING)
    assert model.pedals(4.02) is PEDALS and model.pedals(4.86) is other
    with pytest.raises(KeyError, match="calibrate"):
        model.pedals(4.4)


def test_round_trips_through_json(tmp_path):
    MODEL.save(tmp_path / "model.json")
    assert EgoModel.load(tmp_path / "model.json") == MODEL


def test_loading_the_old_one_acceleration_per_command_model_says_to_calibrate_again(tmp_path):
    (tmp_path / "old.json").write_text('{"accel": {"2.0": 2.5}, "brake_backup": -4.0, "go_backup": 2.0, "yaw_rate_gain": 0.4}')
    with pytest.raises(ValueError, match="calibrate"):
        EgoModel.load(tmp_path / "old.json")


@pytest.mark.parametrize(
    "bad",
    [
        dict(carry=1.0),  # would never settle
        dict(brake_slack=-0.1),  # must make braking weaker
        dict(go_slack=0.1),  # must make accelerating weaker
        dict(before={-2.0: 0.0, 2.0: 0.0}),  # commands differ from `now`
    ],
)
def test_impossible_models_are_refused(bad):
    good = dict(length=4.0, carry=0.5, now=PEDALS.now, before=PEDALS.before, drag=0.0, brake_slack=0.0, go_slack=0.0)
    with pytest.raises(ValueError):
        PedalResponse(**{**good, **bad})


def test_an_uncalibrated_command_is_refused():
    with pytest.raises(KeyError, match="calibrate"):
        PEDALS.acceleration(1.0, 0.0, 1.0, 0.0)


def test_yaw_is_in_radians_and_unclipped():
    state = EgoState(speed=4.0, accel=0.0, pedal=0.0, yaw=math.pi, yaw_rate=1.0, steer=0.0)
    assert MODEL.step(PEDALS, state, 0.0, 0.0).yaw == pytest.approx(math.pi + 0.05)
    assert np.isfinite(MODEL.travel(PEDALS, 0.0, 0.0, 0.0, 2.0, 5)).all()
