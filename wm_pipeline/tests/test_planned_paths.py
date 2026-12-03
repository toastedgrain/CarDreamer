"""Tests for planned_paths.py, on a small made-up lane map: a road along +x that splits into left, straight and right."""

from enum import Enum
from types import SimpleNamespace

import numpy as np

from wm_pipeline.planned_paths import lanes_ahead, planned_paths


class Command(Enum):  # the values of CarDreamer's Command (carla_manager/utils.py:8-16)
    LaneFollow = "LaneFollow"
    LaneChangeLeft = "ChangeLaneLeft"
    Left = "Left"
    Straight = "Straight"


class Waypoint:
    """The part of carla.Waypoint planned_paths reads. A lane is a straight line of `length` m, then its successors."""

    LANES = {
        # road id: (start x, start y, direction, length, the roads it leads to)
        1: (0.0, 0.0, (1.0, 0.0), 10.0, (2, 3, 4)),  # before the crossing
        2: (10.0, 0.0, (0.0, -1.0), 10.0, (5,)),  # through the crossing, left
        3: (10.0, 0.0, (1.0, 0.0), 10.0, ()),  # straight on, where the map ends
        4: (10.0, 0.0, (0.0, 1.0), 10.0, (6,)),  # right
        5: (10.0, -10.0, (0.0, -1.0), 100.0, ()),  # the road after the left turn
        6: (10.0, 10.0, (0.0, 1.0), 100.0, ()),
    }

    def __init__(self, road_id, along):
        x, y, d, _, _ = self.LANES[road_id]
        self.road_id, self.lane_id, self._along = road_id, -1, along
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x + d[0] * along, y=y + d[1] * along))

    def next(self, distance):
        _, _, _, length, successors = self.LANES[self.road_id]
        if self._along + distance < length:
            return [Waypoint(self.road_id, self._along + distance)]
        return [Waypoint(road, self._along + distance - length) for road in successors]


def test_follows_the_plan_through_a_crossing_and_fills_in_the_points_between():
    # What CARLA's traffic manager gives: one waypoint per command, not a dense path.
    plan = [(Command.LaneFollow, Waypoint(1, 2.0)), (Command.Left, Waypoint(2, 0.5))]
    (path,) = planned_paths(plan)
    assert path.shape[1] == 2 and path.dtype == np.float64
    np.testing.assert_allclose(path[0], [2.0, 0.0])
    np.testing.assert_allclose(path[8], [10.0, 0.0])  # the crossing
    np.testing.assert_allclose(path[9:], [[10.0, -i] for i in range(1, len(path) - 8)])  # then left
    assert 44.0 <= np.linalg.norm(np.diff(path, axis=0), axis=1).sum() <= 46.0


def test_past_the_end_of_the_plan_every_lane_is_possible():
    paths = planned_paths([(Command.LaneFollow, Waypoint(1, 2.0))])
    ends = sorted(tuple(np.round(p[12], 6)) for p in paths)
    assert ends == [(10.0, -4.0), (10.0, 4.0), (14.0, 0.0)]


def test_a_car_already_in_the_crossing_stays_in_its_lane():
    (path,) = planned_paths([(Command.Left, Waypoint(2, 3.0)), (Command.LaneFollow, Waypoint(5, 0.0))])
    np.testing.assert_allclose(path[0], [10.0, -3.0])
    assert (path[:, 0] == 10.0).all()


def test_a_path_stops_where_the_map_ends():
    (path,) = planned_paths([(Command.Straight, Waypoint(3, 0.0))])
    np.testing.assert_allclose(path[-1], [19.0, 0.0])


def test_no_plan_or_a_lane_change_gives_no_path():
    assert planned_paths([]) == ()
    # A lane change crosses lanes part-way, which following lanes can't describe.
    assert planned_paths([(Command.LaneFollow, Waypoint(1, 0.0)), (Command.LaneChangeLeft, Waypoint(2, 0.0))]) == ()


def test_a_single_point_is_not_a_path():
    assert planned_paths([(Command.Straight, Waypoint(3, 9.5))]) == ()


def test_lanes_ahead_gives_every_lane_a_car_at_this_point_may_take():
    ends = sorted(tuple(np.round(p[14], 6)) for p in lanes_ahead(Waypoint(1, 0.0)))
    assert ends == [(10.0, -4.0), (10.0, 4.0), (14.0, 0.0)]
