"""Stage 4 tests: the CBF safety filter and its calibration. No CARLA or model needed, except the last test.

The closed-loop tests move the ego with the filter's own EgoModel (or a car that brakes worse than it expects) and the
other cars at constant velocity, so they check the filter's logic (never letting its model reach a collision or leave
the corridor), not CARLA's physics.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from wm_pipeline.actions import Action, ActionConfig
from wm_pipeline.cbf import CBFConfig, CBFSafetyFilter, PlannedCars, RoutePath, covering_circles, distance_to_polyline, footprint
from wm_pipeline.cbf_calibration import RouteOffsetRecorder, drive_fixed_commands, response_report
from wm_pipeline.ego_model import EgoModel, EgoState, PedalResponse, SteeringResponse
from wm_pipeline.mock_env import MockCarDreamerEnv
from wm_pipeline.observation import GroundTruthState, Observation, RouteInstruction, TrafficEntry, VehicleState
from wm_pipeline.runner import EpisodeLog, StepRecord, run_episode

pytestmark = pytest.mark.filterwarnings("ignore:.*truncated to dtype int32.*")

DT = 0.1
# A car that answers late and gradually, like the ones on CARLA: braking builds up to about -6 m/s^2, going to +2.5.
CAR = PedalResponse(
    length=4.0, carry=0.4, now={-2.0: -2.0, 0.0: -0.2, 2.0: 0.1}, before={-2.0: -1.6, 0.0: 0.0, 2.0: 1.4}, drag=-0.05, brake_slack=0.8, go_slack=-0.3
)
MODEL = EgoModel(
    cars=(CAR, replace(CAR, length=4.8)),  # the test ego below is 4.0 m long, the mock env's 4.8 m
    steering=SteeringResponse(carry=0.5, now=0.1, before=0.125),  # settles at yaw rate = 0.45 x speed x steer
)
ACTIONS = ActionConfig(discrete_steer=(-0.6, -0.2, 0.0, 0.2, 0.6))  # left turn's (common.yaml's) steer values


def index(acc, steer):
    return ACTIONS.discrete_acc.index(acc) * len(ACTIONS.discrete_steer) + ACTIONS.discrete_steer.index(steer)


ACCELERATE, COAST, BRAKE = index(2.0, 0.0), index(0.0, 0.0), index(-2.0, 0.0)


def car(actor_id, x, y, yaw_deg=0.0, speed=0.0, length=4.0, width=1.8, paths=()):
    """A VehicleState with its outline built the way WorldManager builds it (world_manager.py:279-304)."""
    yaw = math.radians(yaw_deg)
    l, w = length / 2, width / 2
    local = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]).T
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    polygon = (rotation @ local).T + np.array([x, y])
    velocity = speed * np.array([math.cos(yaw), math.sin(yaw)])
    return VehicleState(actor_id=actor_id, position=np.array([x, y], float), yaw_deg=float(yaw_deg), velocity=velocity, polygon=polygon, paths=tuple(paths))


def straight_route(ego_x, y=0.0, n=60, spacing=1.0):
    """An observation whose route runs along y = `y` in +x, from just ahead of the ego."""
    xs = math.floor(ego_x) + spacing * np.arange(1, n + 1)
    waypoints = np.column_stack([xs, np.full(n, y), np.zeros(n)])
    return Observation(bev=np.zeros((128, 128, 3), np.uint8), instruction=RouteInstruction(waypoints))


def overlap(a: VehicleState, b: VehicleState) -> bool:
    """Exact overlap test for cars whose yaw is a multiple of 90 degrees (axis-aligned boxes)."""
    half_a, half_b = np.ptp(a.polygon, axis=0) / 2, np.ptp(b.polygon, axis=0) / 2
    return bool(np.all(np.abs(a.position - b.position) < half_a + half_b))


def drive(cbf, nominal, ego_x, ego_v, others, steps, truth=CAR):
    """
    Closed loop along a straight route: the filter picks each action, the ego answers it like `truth` does, the others
    keep their velocity. Returns the ego's x at every step and whether it ever overlapped another car.
    """
    x, state, xs, touched = ego_x, EgoState(speed=ego_v, yaw=0.0), [], False
    for t in range(steps):
        ego = car(0, x, 0.0, 0.0, state.speed)
        moved = tuple(car(c.actor_id, *(c.position + c.velocity * t * DT), c.yaw_deg, c.speed) for c in others)
        touched |= any(overlap(ego, other) for other in moved)
        u = cbf(Action.from_index(nominal, ACTIONS), GroundTruthState(timestep=t, ego=ego, others=moved), straight_route(x))
        following = MODEL.step(truth, state, u.acc, 0.0)
        x, state = x + 0.5 * (state.speed + following.speed) * DT, following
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


@pytest.mark.parametrize("side", [-0.6, 0.0, 0.6])
def test_the_path_starts_where_the_car_really_points(side):
    # The next route point is close and off to one side, as it is whenever the car is a little beside its route.
    waypoints = np.column_stack([np.arange(0.4, 30, 0.8), np.full(37, side)])
    path = RoutePath(np.zeros(2), np.array([1.0, 0.0]), waypoints)
    position, heading = path.pose(np.linspace(0.0, 25.0, 100))
    np.testing.assert_allclose(position[0], [0.0, 0.0])
    angles = np.degrees(np.arctan2(heading[:, 1], heading[:, 0]))
    assert abs(angles[0]) < 4.0  # not the 56 degrees of the line to the next route point
    assert np.abs(np.diff(angles)).max() < 6.0  # and it turns gradually from there
    np.testing.assert_allclose(position[-1, 1], side, atol=1e-6)  # having joined the route


def test_the_path_follows_a_route_that_turns():
    # A 90 degree left turn of radius 10 m, with the car on it and pointing along it.
    a = np.linspace(0, math.pi / 2, 40)[1:]
    path = RoutePath(np.zeros(2), np.array([1.0, 0.0]), np.column_stack([10 * np.sin(a), 10 - 10 * np.cos(a)]))
    position, _ = path.pose(np.linspace(0.0, 15.0, 60))
    distance_from_centre = np.linalg.norm(position - [0.0, 10.0], axis=1)
    np.testing.assert_allclose(distance_from_centre, 10.0, atol=0.15)


def test_a_route_that_runs_sideways_or_has_ended_still_gives_a_path():
    for waypoints in (np.zeros((0, 2)), np.array([[1.0, 0.1]]), np.column_stack([np.zeros(20), np.arange(20) * 0.8])):
        position, heading = RoutePath(np.zeros(2), np.array([1.0, 0.0]), waypoints).pose(np.array([0.0, 3.0, 10.0]))
        assert np.isfinite(position).all() and np.isfinite(heading).all()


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
    x, y, state, offsets = 0.0, 1.5, EgoState(speed=5.0, yaw=math.radians(10.0)), []
    for t in range(60):
        ego = car(0, x, y, math.degrees(state.yaw), state.speed)
        u = cbf(Action.from_index(index(0.0, 0.6), ACTIONS), GroundTruthState(timestep=t, ego=ego, others=()), straight_route(x))
        following = MODEL.step(CAR, state, u.acc, u.steer)
        speed, yaw = (state.speed + following.speed) / 2, (state.yaw + following.yaw) / 2
        x, y, state = x + speed * DT * math.cos(yaw), y + speed * DT * math.sin(yaw), following
        offsets.append(abs(y))
    assert max(offsets) <= CBFConfig().max_offset


def test_stays_clear_when_the_car_brakes_weaker_than_the_model_by_the_expected_amount():
    # This car's brake gives 0.8 m/s^2 less than the model says: what brake_slack is there for.
    weaker = replace(CAR, now={**CAR.now, -2.0: CAR.now[-2.0] + 0.8 * (1 - CAR.carry)})
    cbf = CBFSafetyFilter(MODEL)
    xs, touched = drive(cbf, ACCELERATE, ego_x=0.0, ego_v=8.0, others=[car(1, 40.0, 0.0)], steps=100, truth=weaker)
    assert not touched and xs[-1] < 40.0 - 4.0
    assert cbf.episode_summary()["cbf/min_h_car"] >= 0.0  # it also kept the whole 0.5 m margin


@pytest.mark.parametrize("slack", ["brake_slack", "go_slack"])
def test_a_less_reliable_pedal_makes_the_same_spot_less_safe(slack):
    # For the brake: a stopped car ahead. For the throttle: cars ahead of and behind a crossing lane it must get out of.
    others = (car(1, 14.0, 0.0),) if slack == "brake_slack" else (car(1, 15.0, -12.0, yaw_deg=90.0, speed=7.0),)
    x, speed = (0.0, 6.0) if slack == "brake_slack" else (13.0, 3.0)
    h = []
    for value in (0.0, 1.0 if slack == "brake_slack" else -1.0):
        model = replace(MODEL, cars=(replace(CAR, **{"brake_slack": 0.0, "go_slack": 0.0, slack: value}),))
        cbf = CBFSafetyFilter(model)
        _step(cbf, 0, COAST, x, speed, others)
        h.append(cbf.history[-1].h_car)
    assert h[1] < h[0] - 0.05


# --- the filter remembers the last step, because the car answers late -------------------------------------------------


def _step(cbf, t, nominal, x, speed, others, traffic_entry=None):
    gt = GroundTruthState(timestep=t, ego=car(0, x, 0.0, 0.0, speed), others=others, entry=traffic_entry)
    return cbf(Action.from_index(nominal, ACTIONS), gt, straight_route(x))


def test_what_was_commanded_last_step_changes_how_safe_the_same_spot_is():
    ahead = (car(1, 16.0, 0.0),)
    h = {}
    for nominal in (ACCELERATE, BRAKE):
        cbf = CBFSafetyFilter(MODEL)
        _step(cbf, 0, nominal, 0.0, 6.0, ())  # nothing around, so the nominal command is the one given
        _step(cbf, 1, COAST, 0.6, 6.0, ahead)  # the same position and speed either way
        h[nominal] = cbf.history[-1].h_car
    assert h[ACCELERATE] < h[BRAKE] - 0.05  # still accelerating for a moment, so it stops closer to the car


def test_speeding_up_over_the_last_step_makes_the_same_spot_less_safe():
    ahead = (car(1, 16.0, 0.0),)
    h = []
    for speed_before in (5.8, 6.2):
        cbf = CBFSafetyFilter(MODEL)
        _step(cbf, 0, COAST, 0.0, speed_before, ())
        _step(cbf, 1, COAST, 0.6, 6.0, ahead)
        h.append(cbf.history[-1].h_car)
    assert h[0] < h[1]


def test_a_new_episode_forgets_the_last_one():
    ahead = (car(1, 16.0, 0.0),)
    fresh, used = CBFSafetyFilter(MODEL), CBFSafetyFilter(MODEL)
    _step(used, 0, ACCELERATE, 0.0, 2.0, ())
    for cbf in (fresh, used):
        _step(cbf, 0, COAST, 0.6, 6.0, ahead)
    assert used.history[-1].h_car == fresh.history[-1].h_car


def test_turning_already_under_way_counts_for_the_road():
    # Steered hard away from the route in the last step: the late part of that turn is still to come.
    h = {}
    for steer in (0.0, 0.6):
        cbf = CBFSafetyFilter(MODEL)
        for t, nominal in ((0, index(0.0, steer)), (1, COAST)):
            gt = GroundTruthState(timestep=t, ego=car(0, 0.5 * t, 1.0, 5.0, 5.0), others=())
            cbf(Action.from_index(nominal, ACTIONS), gt, straight_route(0.5 * t))
        assert cbf.history[0].status == "kept"
        h[steer] = cbf.history[-1].h_road
    assert h[0.6] < h[0.0] - 0.05


# --- what the other cars will do, and how far ahead to look -------------------------------------------------------------


def _crossing_car(y, speed):
    return (car(1, 15.0, y, yaw_deg=90.0, speed=speed),)


# In the tests with a speed history, the earlier steps have the car far away, where the filter leaves the driver alone.


def test_a_car_that_is_speeding_up_is_expected_to_keep_speeding_up():
    # Now at 4 m/s, 14 m before the ego's path. At a steady 4 m/s the ego is gone before it comes; speeding up it is not.
    h = {}
    for gain in (0.0, 0.3):  # m/s per step: steady, or speeding up at 3 m/s^2 like traffic that just started
        cbf = CBFSafetyFilter(MODEL)
        for t in range(4):
            _step(cbf, t, COAST, 11.0, 3.0, _crossing_car(-14.0 if t == 3 else -58.0, 4.0 - gain * (3 - t)))
        h[gain] = cbf.history[-1].h_car
    assert h[0.3] < h[0.0] - 0.5


def test_a_car_that_is_slowing_down_might_also_keep_its_speed():
    # Slowing down must not make the filter count on the car stopping short.
    h = {}
    for gain in (0.0, -0.3):
        cbf = CBFSafetyFilter(MODEL)
        for t in range(4):
            _step(cbf, t, COAST, 11.0, 3.0, _crossing_car(-8.0 if t == 3 else -58.0, 4.0 - gain * (3 - t)))
        h[gain] = cbf.history[-1].h_car
    assert h[-0.3] <= h[0.0] + 1e-9


def test_a_new_episode_forgets_how_the_other_cars_moved():
    used, fresh = CBFSafetyFilter(MODEL), CBFSafetyFilter(MODEL)
    _step(used, 0, COAST, 11.0, 3.0, _crossing_car(-14.0, 1.0))
    for cbf in (used, fresh):
        _step(cbf, 0, COAST, 11.0, 3.0, _crossing_car(-14.0, 4.0))
    assert used.history[-1].h_car == fresh.history[-1].h_car


# --- other cars whose plan is known -----------------------------------------------------------------------------------


def line(*corners):
    """A path through the corners, with a point every metre, like planned_paths gives."""
    points = [np.array(corners[0], float)]
    for a, b in zip(corners[:-1], corners[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = int(round(np.linalg.norm(b - a)))
        points += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.stack(points)


def how_safe(other, ego_speed=0.0):
    """h_car for an ego at the origin, pointing along +x."""
    cbf = CBFSafetyFilter(MODEL)
    cbf(Action.from_index(COAST, ACTIONS), GroundTruthState(0, car(0, 0.0, 0.0, speed=ego_speed), (other,)), straight_route(0.0))
    return cbf.history[-1].h_car


# A car coming from the side, straight at the ego, 1.3 s away. Its plan may be to turn off first, or to keep coming.
COMING = car(1, 1.0, -11.0, yaw_deg=90.0, speed=6.0)
TURNS_OFF = line((1.0, -11.0), (1.0, -7.0), (51.0, -7.0))
KEEPS_COMING = line((1.0, -11.0), (1.0, 39.0))


def test_a_car_that_will_turn_off_first_is_no_danger():
    assert how_safe(COMING) < 0  # without a plan it is expected to keep straight on, into the ego
    assert how_safe(replace(COMING, paths=(KEEPS_COMING,))) < 0
    assert how_safe(replace(COMING, paths=(TURNS_OFF,))) > 2.0


def test_a_car_that_will_turn_into_the_ego_is_a_danger():
    passing = car(1, -4.0, -8.0, yaw_deg=0.0, speed=5.0)  # drives past the ego, 8 m to its side
    assert how_safe(passing) > 2.0
    assert how_safe(replace(passing, paths=(line((-4.0, -8.0), (0.0, -8.0), (0.0, 42.0)),))) < 0


def test_a_car_that_may_take_several_lanes_must_be_safe_in_all_of_them():
    off, on = how_safe(replace(COMING, paths=(TURNS_OFF,))), how_safe(replace(COMING, paths=(KEEPS_COMING,)))
    assert how_safe(replace(COMING, paths=(TURNS_OFF, KEEPS_COMING))) == pytest.approx(min(off, on))


def test_a_standing_car_may_set_off_along_its_plan():
    waiting = car(1, 1.0, -6.0, yaw_deg=90.0)
    assert how_safe(waiting) > 1.5  # without a plan it is expected to stay where it is, about 2 m clear of the ego
    assert how_safe(replace(waiting, paths=(line((1.0, -6.0), (1.0, 44.0)),))) < 0


def test_a_planned_car_may_be_anywhere_between_slowing_down_and_speeding_up():
    ahead = replace(car(1, 0.0, 0.0, speed=6.0), paths=(line((1.0, 0.0), (60.0, 0.0)),))
    cars = PlannedCars([ahead], CBFConfig(plan_speed_up=3.0, plan_slow_down=3.0, plan_top_speed=9.0, n_circles=1))
    radius = math.hypot(2.0, 0.9)  # one circle around a 4.0 x 1.8 m car

    def gap(t, x):  # from the car's circle to a point at (x, 0), t seconds from now; 0.5 m: the spacing of the places
        return cars.clearance(np.array([t]), np.array([[[x, 0.0]]]), 0.0) + radius

    # After 2 s: 12 - 6 m if it slows down at 3 m/s^2, 1 s x 7.5 m/s + 1 s x 9 m/s if it speeds up and reaches 9 m/s.
    for x in (6.0, 9.0, 12.0, 16.5):
        assert gap(2.0, x) == pytest.approx(0.0, abs=0.26)
    assert gap(2.0, 3.0) == pytest.approx(3.0, abs=0.51)
    assert gap(2.0, 20.0) == pytest.approx(3.5, abs=0.51)
    assert gap(4.0, 4.0) == pytest.approx(2.0, abs=0.51)  # it stopped after 6 m and stays there


def test_a_car_without_a_plan_is_predicted_next_to_one_with_a_plan():
    cbf = CBFSafetyFilter(MODEL)
    for others in ((COMING,), (COMING, replace(COMING, actor_id=2, paths=(TURNS_OFF,)))):
        cbf(Action.from_index(COAST, ACTIONS), GroundTruthState(0, car(0, 0.0, 0.0), others), straight_route(0.0))
        assert cbf.history[-1].h_car == pytest.approx(how_safe(COMING))


def test_far_away_planned_cars_do_not_matter():
    far = replace(car(1, 200.0, 0.0, speed=5.0), paths=(line((200.0, 0.0), (245.0, 0.0)),))
    assert how_safe(far) == CBFConfig().h_cap


# --- cars that are not there yet --------------------------------------------------------------------------------------


def entry(x, y, yaw_deg, *lanes, min_gap=6.0):
    return TrafficEntry(car=car(-1, x, y, yaw_deg=yaw_deg, length=4.9, width=2.0, paths=lanes), min_gap=min_gap)


def how_safe_with_entry(ego_x, traffic_entry, *others, ego_speed=0.0, expect_new_cars=1):
    cbf = CBFSafetyFilter(MODEL, CBFConfig(plan_speed_up=3.0, plan_slow_down=3.0, expect_new_cars=expect_new_cars))
    gt = GroundTruthState(0, car(0, ego_x, 0.0, speed=ego_speed), tuple(others), entry=traffic_entry)
    cbf(Action.from_index(COAST, ACTIONS), gt, straight_route(ego_x))
    return cbf.history[-1].h_car


FAR_CROSSING = entry(0.0, -100.0, 90.0, line((0.0, -100.0), (0.0, 50.0)))  # a lane across the route at x = 0; new cars need over 10 s


def test_standing_on_a_crossing_lane_is_unsafe_even_while_it_is_empty():
    blocked_ahead = car(1, 7.5, 0.0)  # a stopped car, so driving on is no way out
    assert how_safe_with_entry(0.0, None, blocked_ahead) > 0
    assert how_safe_with_entry(0.0, FAR_CROSSING, blocked_ahead) < 0
    assert how_safe_with_entry(-6.0, FAR_CROSSING, blocked_ahead) > 0  # standing before the lane is fine


def test_driving_on_over_an_empty_crossing_lane_is_safe():
    assert how_safe_with_entry(0.0, FAR_CROSSING, ego_speed=3.0) > 0


@pytest.mark.parametrize("nominal", [BRAKE, COAST])
def test_once_in_a_crossing_it_drives_out_even_if_the_policy_stops(nominal):
    cbf = CBFSafetyFilter(MODEL)
    u = _step(cbf, 0, nominal, 0.0, 2.0, (), FAR_CROSSING)  # on the lane, which is empty
    assert u.acc == 2.0
    assert cbf.history[-1].status == "changed"


def test_before_a_crossing_it_may_still_stop():
    assert _step(CBFSafetyFilter(MODEL), 0, BRAKE, -8.0, 2.0, (), FAR_CROSSING).acc == -2.0  # stops 4 m before the lane
    assert _step(CBFSafetyFilter(MODEL), 0, BRAKE, -3.8, 0.0, (), FAR_CROSSING).acc == -2.0  # stands 0.8 m before it


def test_a_lane_in_the_egos_own_direction_is_no_crossing():
    own_lane = entry(-100.0, 0.0, 0.0, line((-100.0, 0.0), (50.0, 0.0)))
    assert how_safe_with_entry(0.0, own_lane, car(1, 7.5, 0.0)) == pytest.approx(how_safe_with_entry(0.0, None, car(1, 7.5, 0.0)))


def test_oncoming_traffic_counts_as_crossing():
    oncoming = entry(100.0, 0.0, 180.0, line((100.0, 0.0), (-50.0, 0.0)))
    assert how_safe_with_entry(0.0, oncoming, car(1, 7.5, 0.0)) < 0


NEAR_CROSSING = entry(0.0, -9.0, 90.0, line((0.0, -9.0), (0.0, 50.0)))


def test_a_new_car_may_appear_at_the_entry_now():
    assert how_safe_with_entry(0.0, FAR_CROSSING) > 0  # the ego can still drive off the lane ...
    assert how_safe_with_entry(0.0, NEAR_CROSSING) < 0  # ... but not before a car that appears this close


def test_new_cars_are_only_expected_if_asked_for():
    assert how_safe_with_entry(-9.0, NEAR_CROSSING, ego_speed=4.0) < how_safe_with_entry(-9.0, NEAR_CROSSING, ego_speed=4.0, expect_new_cars=0)
    assert how_safe_with_entry(0.0, NEAR_CROSSING, expect_new_cars=0) == pytest.approx(how_safe_with_entry(0.0, FAR_CROSSING, expect_new_cars=0))
    # Never stopping in the crossing doesn't depend on it.
    assert how_safe_with_entry(0.0, NEAR_CROSSING, car(1, 7.5, 0.0), expect_new_cars=0) < 0
    assert CBFConfig().expect_new_cars == 0


def test_a_new_car_appears_only_when_the_last_one_is_far_enough_away():
    # The last car has just come in and turns off, so it is no danger itself, but the next one has to wait for it.
    last = car(1, 0.0, -9.0, yaw_deg=90.0, paths=(line((0.0, -9.0), (0.0, -8.0), (-45.0, -8.0)),))
    assert how_safe_with_entry(0.0, NEAR_CROSSING) < 0 < how_safe_with_entry(0.0, NEAR_CROSSING, last)


def test_a_last_car_that_stays_near_the_entry_keeps_new_cars_out():
    parked = car(1, 0.0, -10.0, yaw_deg=90.0, paths=(line((0.0, -9.5), (0.0, -8.5), (-45.0, -8.5)),))
    wide_gap = entry(0.0, -9.0, 90.0, line((0.0, -9.0), (0.0, 50.0)), min_gap=500.0)  # not reached in any time that matters
    assert how_safe_with_entry(0.0, wide_gap, parked) > 0


def test_cars_that_have_not_been_placed_yet_do_not_hold_up_the_next_one():
    # CARLA reports a car at the map's origin for one step after it spawns; that is not "near the entry".
    origin = car(1, 0.0, 0.0, paths=(line((0.0, 0.0), (9.0, 0.0)),))
    shifted = entry(100.0, -9.0, 90.0, line((100.0, -9.0), (100.0, 50.0)))
    assert how_safe_with_entry(100.0, shifted, origin) == pytest.approx(how_safe_with_entry(100.0, shifted))


def test_stopping_in_the_path_of_a_car_four_seconds_away_is_already_unsafe():
    # The ego creeps with its front in the crossing lane; the car needs 28 / 7 = 4 s. Braking there would get it hit.
    braking = CBFSafetyFilter(replace(MODEL, cars=(replace(CAR, now={**CAR.now, 2.0: -5.0}, before={**CAR.before, 2.0: 0.0}, go_slack=0.0),)))
    _step(braking, 0, BRAKE, 13.0, 0.3, _crossing_car(-28.0, 7.0))  # this car's throttle does nothing, so only braking is left
    assert braking.history[-1].h_car < 0


def test_when_nothing_is_safe_it_commits_to_the_better_backup():
    # Stopped 0.1 m from a crossing car's path, less than the margin: no action fixes that. The driver keeps pressing the
    # throttle; the filter must hold the brake every single step, not alternate, until the car has passed.
    cbf = CBFSafetyFilter(MODEL)
    x = 15.0 - 0.9 - 2.0 - 0.1
    chosen = []
    for t in range(8):
        u = _step(cbf, t, ACCELERATE, x, 0.0, _crossing_car(-14.0 + 0.7 * t, 7.0))
        chosen.append(u.acc)
    assert all(d.status == "infeasible" and d.h_car < 0 for d in cbf.history)
    assert chosen == [-2.0] * 8


def test_even_when_nothing_is_safe_it_stays_on_the_road():
    # As in test_the_road_barrier_turns_the_ego_back_towards_its_route, but with a car that can't be avoided right ahead.
    cbf = CBFSafetyFilter(MODEL)
    gt = GroundTruthState(timestep=0, ego=car(0, 0.0, 2.2, 10.0, 5.0), others=(car(1, 5.0, 2.2),))
    u = cbf(Action.from_index(index(0.0, 0.6), ACTIONS), gt, straight_route(0.0))
    assert cbf.history[-1].status == "infeasible"
    assert u.steer < 0


def test_a_car_that_was_not_calibrated_is_refused():
    cbf = CBFSafetyFilter(MODEL)
    gt = GroundTruthState(timestep=0, ego=car(0, 0.0, 0.0, 0.0, 3.0, length=3.3), others=())
    with pytest.raises(KeyError, match="3.30 m.*calibrate"):
        cbf(Action.from_index(COAST, ACTIONS), gt, straight_route(0.0))


def test_the_summary_counts_each_episode_separately():
    cbf = CBFSafetyFilter(MODEL)
    drive(cbf, ACCELERATE, ego_x=0.0, ego_v=6.0, others=[car(1, 25.0, 0.0)], steps=80)
    assert cbf.episode_summary()["cbf/overridden_steps"] > 0
    drive(cbf, ACCELERATE, ego_x=0.0, ego_v=5.0, others=[], steps=10)  # a new episode starts at timestep 0
    assert cbf.episode_summary()["cbf/overridden_steps"] == 0 and len(cbf.history) == 10


# --- measuring the response on recorded driving (the fit itself: test_cbf_calibration.py) ----------------------------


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
