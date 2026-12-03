"""
Where another car plans to drive, as a line of points the CBF can predict it along.

The other cars are driven by CARLA's Traffic Manager, and CarDreamer already reads their plans every step
(WorldManager.actor_actions) to draw them into the BEV: the orange lines the policy sees. So the CBF uses nothing the
policy doesn't have. A plan is short: [(command, waypoint), ...] with one waypoint wherever the command changes (start
of the turn, end of the turn) and it reaches about 15 m ahead. planned_paths fills in the points between and beyond,
by walking along CARLA's lanes.
"""

from typing import List, Sequence, Set, Tuple

import numpy as np

SPACING = 1.0  # between points [m]
LENGTH = 45.0  # how far ahead a path goes [m]: 5 s (the CBF's horizon) at the traffic's top speed, about 8.6 m/s


def planned_paths(plan: Sequence[Tuple]) -> Tuple[np.ndarray, ...]:
    """
    The lines a car may follow, each (M, 2) float64 points (x, y) [m]. Usually one; where the road splits beyond the end
    of the plan, one per lane the car may take. Empty if the plan is unknown.

    :param plan: WorldManager.actor_actions[id], a list of (Command, carla.Waypoint), nearest first.
    """
    # A lane change leaves its lane part-way, which walking along lanes can't describe.
    if len(plan) == 0 or any(command.value.startswith("ChangeLane") for command, _ in plan):
        return ()
    return _walk(plan[0][1], {(waypoint.road_id, waypoint.lane_id) for _, waypoint in plan})


def lanes_ahead(waypoint) -> Tuple[np.ndarray, ...]:
    """Every line a car at this carla.Waypoint may follow, in the same form as planned_paths."""
    return _walk(waypoint, set())


def _walk(start, planned_lanes: Set[Tuple[int, int]]) -> Tuple[np.ndarray, ...]:
    """Walk LENGTH m along the lanes from `start`. Where the road splits, take the planned lane, or all if none is."""
    finished: List[List] = []
    unfinished: List[List] = [[start]]
    while unfinished:
        path = unfinished.pop()
        following = path[-1].next(SPACING) if (len(path) - 1) * SPACING < LENGTH else []
        if not following:  # long enough, or the map ends here
            finished.append(path)
        planned = [waypoint for waypoint in following if (waypoint.road_id, waypoint.lane_id) in planned_lanes]
        unfinished.extend(path + [waypoint] for waypoint in planned or following)
    points = [np.array([(w.transform.location.x, w.transform.location.y) for w in path], dtype=np.float64) for path in finished]
    return tuple(p for p in points if len(p) > 1)  # a single point has no direction
