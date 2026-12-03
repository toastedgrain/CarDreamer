"""
Stage 4: a control barrier function (CBF) safety filter between the planner and env.step().

    u_safe = argmin_u ||u - u_nom||^2   subject to   h_i(x_{k+1}(u)) >= (1 - gamma_i) h_i(x_k)   for each barrier i

Safe set: C = {the ego overlaps no other car} intersected with {the ego stays inside the road corridor}, written as two
barrier functions, each >= 0 exactly on its part of the safe set:

h_car(x)   There is a backup manoeuvre, braking to a stop or keeping on accelerating along the route, under which the
           ego's footprint stays at least `margin` m clear of every other car for the next `horizon` seconds. A car whose
           plan is known (planned_paths.py) follows it, at any speed it can reach; any other car drives straight on, at
           its speed or speeding up (or slowing down) as it did over the last few steps.
           Cars that are not there yet (TrafficAhead): braking only counts as safe if the ego then stands clear of every
           lane that crosses its way; once it no longer can, the ego drives on until it is out of the crossing. With
           expect_new_cars, a new car may also come in at the traffic's entry as soon as CarDreamer allows it.
           h_car = max over the two backups of (smallest clearance over the horizon) - margin.
h_road(x)  The point the ego reaches in `lookahead` seconds at its current speed, if its wheel is straight from now on,
           is within `max_offset` m of its route: h_road = max_offset - distance(lookahead point, route). CarDreamer's own
           out-of-lane rule is a distance from the route too (carla_wpt_env.py:148-152, terminal.out_lane_thres = 3 m).

The ego answers its pedals and its wheel late and gradually (ego_model.py), so x holds more than its speed and heading:
also its acceleration and yaw rate over the last step and the last commands, which the filter remembers itself. That is
what makes the condition below work: a command given now still changes the car after the next step, and the backups
simulate that, so h(x_{k+1}) already tells the candidate actions apart.

Where each piece comes from (the papers in notes/cbf_design.md):
- The condition h(x_{k+1}) >= (1 - gamma) h(x_k), gamma in (0, 1], is the discrete-time CBF of Katriniok et al. 2023
  (arXiv 2309.09268, Def. 2): h may shrink by at most a fraction gamma per step, so it never crosses 0.
- Cars move along their paths as in Katriniok et al.: the ego along its route, with the acceleration measured for its
  acc commands (late and gradual, where they use a double integrator); the other cars along the lanes they plan to take,
  with a range of speeds, because CarDreamer's traffic starts from a standstill near the crossing.
- A clearance that already allows for braking is the same idea as He et al. 2021's (arXiv 2103.12382) barrier
  "gap - (v_rel)^2 / (2 a_l)", made two-dimensional by simulating the backup instead of using a formula, so it also
  covers crossing and oncoming traffic, which is what left turns have.
- The road barrier uses the kinematic bicycle in the linearized form of He et al. and Yuan et al. 2023 (arXiv
  2310.06553), where the yaw rate is proportional to speed * steer, plus the lateness measured on CARLA.

The pretrained actor and world model only know CarDreamer's 15 discrete actions, so the minimization is over those 15:
each is checked against both conditions and the closest one that passes is executed. That is the CBF-QP's own
objective, solved exactly over the inputs the agent can execute, and it keeps the world model's action input (one-hot
of u_safe) a real action. If no action passes, the road condition is dropped first (a collision is worse than leaving
the lane), and if none passes the car condition either, the better backup is driven: its acc command is given until
something passes again. (Picking the largest h_car each step instead made the ego switch between brake and throttle.)
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .actions import Action
from .ego_model import EgoModel, EgoState, PedalResponse
from .observation import GroundTruthState, Observation, VehicleState


@dataclass(frozen=True)
class CBFConfig:
    """The filter's tunable numbers. Defaults are starting points to be checked on CARLA."""

    horizon: float = 5.0  # how far ahead the backups are simulated [s]: the left turn's traffic starts about 5 s away
    margin: float = 0.5  # extra clearance kept from every other car [m], on top of the cars' outlines
    gamma_car: float = 0.3  # discrete-time CBF rate for h_car, in (0, 1]: smaller = earlier, gentler reactions
    max_offset: float = 2.5  # road corridor half-width around the route [m]; CarDreamer ends episodes at 3 m
    lookahead: float = 0.5  # h_road looks this far ahead [s]
    gamma_road: float = 0.3  # discrete-time CBF rate for h_road
    h_cap: float = 10.0  # barriers are capped here [m]: beyond this distance nothing is close enough to matter
    car_range: float = 60.0  # cars further than this from the ego are ignored [m]
    plan_speed_up: float = 2.0  # a car with a known plan may speed up this hard [m/s^2] ...
    plan_slow_down: float = 2.0  # ... or slow down this hard, and be anywhere in between ...
    plan_top_speed: float = 9.0  # ... but goes no faster than this [m/s]; the left turn's fastest car did 8.6
    expect_new_cars: int = 0  # 1: also stay clear of a car that may still come in at the traffic's entry (waits longer)
    n_circles: int = 5  # circles covering each car's outline (with 3 a car looks 0.2-0.3 m wider than it is)

    def __post_init__(self):
        if not (0 < self.gamma_car <= 1 and 0 < self.gamma_road <= 1):
            raise ValueError("gamma_car and gamma_road must be in (0, 1]")


@dataclass(frozen=True)
class CBFDecision:
    """What the filter saw and did at one step."""

    timestep: int
    h_car: float  # h_car(x_k) [m]
    h_road: float  # h_road(x_k) [m]
    nominal: int  # index of u_nom
    chosen: int  # index of u_safe
    status: str  # "kept": u_nom passed; "changed": another action passed; "road_relaxed": only without the road
    #              condition; "infeasible": nothing passed the car condition, so the better backup's command was given


# ---- Geometry --------------------------------------------------------------------------------------------------------


def footprint(polygon: np.ndarray) -> Tuple[float, float]:
    """(length, width) [m] of a car from its 4 bounding-box corners, ordered as WorldManager builds them."""
    side_a = float(np.linalg.norm(polygon[1] - polygon[0]))
    side_b = float(np.linalg.norm(polygon[2] - polygon[1]))
    return max(side_a, side_b), min(side_a, side_b)


def covering_circles(length: float, width: float, n: int) -> Tuple[np.ndarray, float]:
    """
    n circles that together cover a length x width rectangle: one circumscribing each of n equal slices along it.
    Returns their centres' offsets along the car's heading [m] (shape (n,)) and their common radius [m].
    Circles make "do two cars overlap?" a distance check, at the cost of a slightly larger outline.
    """
    slice_length = length / n
    offsets = -length / 2 + slice_length * (np.arange(n) + 0.5)
    return offsets, math.hypot(width / 2, slice_length / 2)


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances [m] between points (..., 2), broadcast. The same as np.linalg.norm(a - b, axis=-1), several times faster."""
    d = a - b
    return np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])


def distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance [m] from each of `points` (P, 2) to the nearest point of `polyline` (M >= 2, 2). Shape (P,)."""
    a, b = polyline[:-1], polyline[1:]  # segments (M-1, 2)
    ab = b - a
    lengths2 = np.maximum((ab**2).sum(axis=1), 1e-12)
    t = np.clip((((points[:, None, :] - a[None]) * ab[None]).sum(axis=2)) / lengths2[None], 0.0, 1.0)  # (P, M-1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)


def road_polyline(route_waypoints: np.ndarray) -> Optional[np.ndarray]:
    """
    The route as the road barrier measures distances to it: the (x, y) of its waypoints, extended 10 m back from the
    first one along that waypoint's yaw. The first waypoint is near the ego, so without the extension a point beside
    the ego would be measured against the route's end point rather than against the road. None if there is no route.
    """
    if len(route_waypoints) == 0:
        return None
    first_yaw = math.radians(route_waypoints[0, 2])
    behind = route_waypoints[0, :2] - 10.0 * np.array([math.cos(first_yaw), math.sin(first_yaw)])
    return np.vstack([behind, route_waypoints[:, :2]])


class RoutePath:
    """
    Where the ego will drive, as a polyline indexed by arc length: from its position, along the way it really points, in
    a smooth curve onto the route JOIN_AHEAD m further on, and then along the route. Aiming straight at the next route
    point instead would turn the predicted outline by up to 90 degrees, because that point is less than a metre away.
    """

    JOIN_AHEAD = 4.0

    def __init__(self, start: np.ndarray, heading: np.ndarray, waypoints_xy: np.ndarray):
        start, heading = np.asarray(start, dtype=np.float64), np.asarray(heading, dtype=np.float64)
        rest = np.asarray(waypoints_xy, dtype=np.float64).reshape(-1, 2)
        # Skip waypoints behind the car or too close ahead to curve onto; a route running sideways is joined by distance.
        while len(rest) > 1 and np.dot(rest[0] - start, heading) < self.JOIN_AHEAD and np.linalg.norm(rest[0] - start) < 1.5 * self.JOIN_AHEAD:
            rest = rest[1:]
        points = [start]
        if len(rest) > 0 and np.dot(rest[0] - start, heading) > 0.5:
            # A cubic Hermite curve: leaves along the car's heading, arrives along the route's direction.
            reach = np.linalg.norm(rest[0] - start)
            direction = rest[1] - rest[0] if len(rest) > 1 else rest[0] - start
            direction = direction / max(np.linalg.norm(direction), 1e-9)
            for u in np.linspace(0, 1, 13)[1:-1]:
                points.append(
                    (2 * u**3 - 3 * u**2 + 1) * start
                    + (u**3 - 2 * u**2 + u) * reach * heading
                    + (-2 * u**3 + 3 * u**2) * rest[0]
                    + (u**3 - u**2) * reach * direction
                )
        for p in rest:
            if np.linalg.norm(p - points[-1]) > 1e-3:  # skip repeated points: a zero-length segment has no direction
                points.append(p)
        if len(points) == 1:  # no route left (e.g. at the destination): assume the ego keeps its heading
            points.append(start + 100.0 * heading)
        self.points = np.stack(points)
        segments = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(segments, axis=1)
        self.directions = segments / self.lengths[:, None]
        self.starts = np.concatenate([[0.0], np.cumsum(self.lengths)[:-1]])

    def pose(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Positions (len(s), 2) and unit headings (len(s), 2) at arc lengths s >= 0; past the end, straight on."""
        index = np.clip(np.searchsorted(self.starts, s, side="right") - 1, 0, len(self.lengths) - 1)
        along = s - self.starts[index]
        return self.points[index] + self.directions[index] * along[:, None], self.directions[index]


class _StraightCars:
    """
    Cars whose plan is unknown: their circles, predicted at constant velocity. A car that is speeding up or slowing down
    appears a second time, predicted at that acceleration until it stands or reaches max_speed, so both futures have to
    be safe.
    """

    def __init__(self, cars: Sequence[VehicleState], accels: Sequence[float], n_circles: int, max_speed: float):
        pairs = [(car, 0.0) for car in cars] + [(car, a) for car, a in zip(cars, accels) if abs(a) >= 0.3]
        self.n = len(pairs)
        if self.n == 0:
            return
        self.position = np.stack([car.position for car, _ in pairs])  # (K, 2)
        yaw = np.radians([car.yaw_deg for car, _ in pairs])
        self.heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)  # CARLA's forward vector is (cos yaw, sin yaw)
        self.speed = np.array([car.speed for car, _ in pairs])  # (K,)
        moving = self.speed > 0.1
        velocity = np.stack([car.velocity for car, _ in pairs])
        self.direction = np.where(moving[:, None], velocity / np.maximum(self.speed, 0.1)[:, None], self.heading)
        self.accel = np.array([a for _, a in pairs])
        # The speed each car ends up at, and when: 0 if it slows down, max_speed (or its speed now) if it speeds up.
        self.final_speed = np.where(self.accel < 0, 0.0, np.where(self.accel > 0, np.maximum(self.speed, max_speed), self.speed))
        self.settled = np.where(self.accel == 0, 0.0, (self.final_speed - self.speed) / np.where(self.accel == 0, 1.0, self.accel))
        circles = [covering_circles(*footprint(car.polygon), n_circles) for car, _ in pairs]
        self.offsets = np.stack([c[0] for c in circles])  # (K, n)
        self.radius = np.array([c[1] for c in circles])  # (K,)

    def centres(self, times: np.ndarray) -> np.ndarray:
        """(J, K, n, 2) circle centres at each of `times` (J,) seconds from now."""
        t = np.minimum(times[:, None], self.settled[None])  # (J, K): how long each car has been changing speed
        travelled = self.speed * t + 0.5 * self.accel * t**2 + self.final_speed * (times[:, None] - t)
        centre = self.position[None] + self.direction[None] * travelled[:, :, None]  # (J, K, 2)
        return centre[:, :, None, :] + self.offsets[None, :, :, None] * self.heading[None, :, None, :]

    def clearance(self, times: np.ndarray, ego_centres: np.ndarray, ego_radius: float) -> float:
        """Smallest gap [m] between the ego's circles (J, n, 2) at `times` (J,) and any of these cars; inf if none."""
        if self.n == 0:
            return np.inf
        gaps = _distances(ego_centres[:, None, :, None, :], self.centres(times)[:, :, None, :, :])  # (J, K, n, n)
        return float((gaps - ego_radius - self.radius[None, :, None, None]).min())


class PlannedCars:
    """
    Cars whose plan is known (VehicleState.paths): each follows its path, at an unknown speed. From its speed now it may
    speed up (at most to plan_top_speed) or slow down (at most to a stop), so at each time it can be anywhere on a stretch
    of its path, and the ego has to stay clear of that whole stretch. A car with several possible paths has to be avoided
    on all of them.
    """

    SPACING = 0.5  # the stretch is checked at places this far apart along the path [m]

    def __init__(self, cars: Sequence[VehicleState], config: CBFConfig, start: float = 0.0):
        """:param start: the cars are only there from this time on [s from now]; for cars that have yet to appear"""
        self.speed_up, self.slow_down, self.top_speed, self.start = config.plan_speed_up, config.plan_slow_down, config.plan_top_speed, start
        # Beyond this gap nothing matters: h_car is capped there.
        self.reach = config.h_cap + config.margin
        self.predicted = []  # per car and path: (speed, places (M, 2), circles (M, n, 2), circle radius, half its length)
        furthest = config.horizon * max([self.top_speed] + [car.speed for car in cars])
        s = np.arange(0.0, furthest + 2 * self.SPACING, self.SPACING)
        for car in cars:
            offsets, radius = covering_circles(*footprint(car.polygon), config.n_circles)
            yaw = math.radians(car.yaw_deg)
            for points in car.paths:
                places, headings = RoutePath(car.position, np.array([math.cos(yaw), math.sin(yaw)]), points).pose(s)
                circles = places[:, None, :] + offsets[None, :, None] * headings[:, None, :]
                self.predicted.append((car.speed, places, circles, radius, np.abs(offsets).max()))

    def _travelled(self, speed: float, accel: float, times: np.ndarray) -> np.ndarray:
        """Distance [m] covered by `times` at a constant acceleration until the car stands or reaches its top speed."""
        final = 0.0 if accel < 0 else max(speed, self.top_speed)
        t = np.minimum(times, (final - speed) / accel)
        return speed * t + 0.5 * accel * t**2 + final * (times - t)

    def clearance(self, times: np.ndarray, ego_centres: np.ndarray, ego_radius: float) -> float:
        """Smallest gap [m] between the ego's circles (J, n, 2) at `times` (J,) and any of these cars; inf if none is near."""
        there = times >= self.start
        if not there.any():
            return np.inf
        times, ego_centres = times[there] - self.start, ego_centres[there]
        smallest = np.inf
        middle = ego_centres.mean(axis=1)  # (J, 2)
        ego_half = np.linalg.norm(ego_centres[0] - middle[0], axis=1).max()
        for speed, places, circles, radius, half in self.predicted:
            # The stretch the car can be on at each time, as first and last place, rounded outwards.
            first = np.floor(self._travelled(speed, -self.slow_down, times) / self.SPACING)[:, None]
            last = np.ceil(self._travelled(speed, self.speed_up, times) / self.SPACING)[:, None]
            index = np.arange(len(places))[None]
            on_stretch = (index >= first) & (index <= last)  # (J, M)
            # Skip the pairs that are too far apart to matter, judging by the two cars' middles: the rest is exact.
            apart = _distances(middle[:, None], places[None]) - ego_half - half - ego_radius - radius  # (J, M)
            apart[~on_stretch] = np.inf
            # The nearest pair first: its gap rules out most of the others.
            j, m = np.unravel_index([np.argmin(apart)], apart.shape)
            if apart[j[0], m[0]] >= min(self.reach, smallest):
                continue
            for _ in range(2):
                gaps = _distances(ego_centres[j][:, :, None], circles[m][:, None, :])  # (pairs, n, n)
                smallest = min(smallest, float(gaps.min()) - ego_radius - radius)
                j, m = np.nonzero(apart <= smallest + 1e-9)  # (at least the nearest pair itself)
        return smallest


class TrafficAhead:
    """Everything the ego has to stay clear of, as h_car sees it at one step."""

    LANE_HALF = 1.0  # half the width of a car driving along a lane [m]

    def __init__(self, gt: GroundTruthState, accels: Dict[int, float], config: CBFConfig, top_speed: float):
        nearby = [car for car in gt.others if np.linalg.norm(car.position - gt.ego.position) <= config.car_range]
        planned, unplanned = [c for c in nearby if c.paths], [c for c in nearby if not c.paths]
        self.cars = [
            _StraightCars(unplanned, [accels[c.actor_id] for c in unplanned], config.n_circles, top_speed),
            PlannedCars(planned, config),
        ]
        self.lanes = []  # (points (M, 2), directions (M, 2)) of every lane new cars may come along
        if gt.entry is not None:
            new = gt.entry.car
            if config.expect_new_cars:
                self.cars.append(PlannedCars([new], config, start=self._next_car_in(gt, self.cars[1])))
            for points in new.paths:
                steps = np.diff(points, axis=0)
                self.lanes.append((points[:-1], steps / np.linalg.norm(steps, axis=1, keepdims=True)))

    @staticmethod
    def _next_car_in(gt: GroundTruthState, cars: PlannedCars) -> float:
        """Time [s] until a new car may appear: when the last one, speeding up, is min_gap m from the entry."""
        entry = gt.entry
        times, start = np.arange(0.0, 10.0, 0.05), 0.0
        for car in gt.others:
            distance = float(np.linalg.norm(car.position - entry.car.position))
            if distance < entry.min_gap:
                away = distance + cars._travelled(car.speed, cars.speed_up, times) >= entry.min_gap
                start = max(start, float(times[np.argmax(away)] if away.any() else times[-1]))
        return start

    def clearance(self, times: np.ndarray, ego_centres: np.ndarray, ego_radius: float) -> float:
        """Smallest gap [m] between the ego's circles (J, n, 2) at `times` (J,) and any car, there now or yet to come."""
        return min(cars.clearance(times, ego_centres, ego_radius) for cars in self.cars)

    def off_the_lanes(self, ego_centres: np.ndarray, heading: np.ndarray, ego_radius: float) -> float:
        """
        Gap [m] between the standing ego's circles (n, 2) and a car driving along any lane that crosses its way; inf if
        there is none. Lanes that run the ego's own way don't count: there, the car behind can stop.
        """
        smallest = np.inf
        for points, directions in self.lanes:
            crossing = points[directions @ heading < 0.7]  # more than 45 degrees from the ego's heading
            if len(crossing) > 0:
                gap = np.linalg.norm(ego_centres[:, None] - crossing[None], axis=-1).min() - ego_radius - self.LANE_HALF
                smallest = min(smallest, float(gap))
        return smallest


# ---- The filter ------------------------------------------------------------------------------------------------------


class CBFSafetyFilter:
    """u_safe = argmin over the 15 actions of ||u - u_nom||^2 subject to the discrete-time CBF conditions."""

    def __init__(self, model: EgoModel, config: CBFConfig = CBFConfig()):
        self.model = model
        self.config = config
        self._n_steps = int(round(config.horizon / model.dt))
        self.history: List[CBFDecision] = []  # this episode's decisions; cleared when a new episode starts
        self._last: Optional[Tuple[int, EgoState, Action]] = None  # the last call's timestep, ego state and answer
        self._speeds: Dict[int, List[float]] = {}  # the other cars' last few speeds [m/s], by actor id

    # ---- barriers ----

    def h_car(
        self,
        path: RoutePath,
        ego_circles: Tuple[np.ndarray, float],
        others: TrafficAhead,
        pedals: PedalResponse,
        state: EgoState,
        s0: float,
        t0: float,
    ) -> Tuple[float, float, bool]:
        """
        h_car for an ego in `state`, s0 m along its route, t0 seconds from now: the larger, over the brake and go
        backups, of the smallest clearance [m] to any other car over the next `horizon` seconds, minus the margin.
        Also returns the acc command of the backup that achieves it, and whether braking would leave the ego standing
        in a crossing.

        Braking leaves the ego standing, for longer than anyone can look ahead. So it only counts as safe if the ego
        then stands clear of every lane that crosses its way, even while that lane is empty: never stop in a crossing.
        """
        times = t0 + self.model.dt * np.arange(self._n_steps + 1)  # (J,)
        offsets, radius = ego_circles
        best, best_command, stops_in_crossing = -np.inf, pedals.brake, False
        for command, slack in ((pedals.brake, pedals.brake_slack), (pedals.go, pedals.go_slack)):
            s = s0 + self.model.travel(pedals, state.speed, state.accel, state.pedal, command, self._n_steps, slack)
            position, heading = path.pose(s)  # (J, 2) each
            ego_centres = position[:, None, :] + offsets[None, :, None] * heading[:, None, :]  # (J, n, 2)
            clearance = others.clearance(times, ego_centres, radius)
            if command == pedals.brake:
                off_the_lanes = others.off_the_lanes(ego_centres[-1], heading[-1], radius)
                stops_in_crossing = off_the_lanes < 0
                clearance = min(clearance, off_the_lanes)
            if clearance > best:
                best, best_command = clearance, command
        return min(best - self.config.margin, self.config.h_cap), best_command, stops_in_crossing

    def h_road(self, route: Optional[np.ndarray], position: np.ndarray, state: EgoState) -> float:
        """h_road [m]: max_offset minus the distance from the route of the point reached in `lookahead` seconds."""
        if route is None:
            return self.config.h_cap
        dt, ahead, yaw, rate, steer = self.model.dt, np.array(position, float), state.yaw, state.yaw_rate, state.steer
        for _ in range(int(round(self.config.lookahead / dt))):
            # The wheel is straight from now on, but the last steer command still acts for one more step, and the turn
            # it started fades out gradually.
            rate, steer = self.model.steering.yaw_rate(state.speed, rate, 0.0, steer), 0.0
            middle = yaw + 0.5 * rate * dt
            ahead += state.speed * dt * np.array([math.cos(middle), math.sin(middle)])
            yaw += rate * dt
        return min(self.config.max_offset - float(distance_to_polyline(ahead[None], route)[0]), self.config.h_cap)

    def _ego_state(self, gt: GroundTruthState) -> EgoState:
        """The ego's state x_k: its speed and heading from gt, and what the filter remembers of the last step."""
        speed, yaw = gt.ego.speed, math.radians(gt.ego.yaw_deg)
        if self._last is None or self._last[0] != gt.timestep - 1:
            return EgoState(speed=speed, yaw=yaw)  # the first step of an episode: nothing has been commanded yet
        _, before, u = self._last
        turn = math.atan2(math.sin(yaw - before.yaw), math.cos(yaw - before.yaw))  # wrapped: yaw jumps at +-180 degrees
        dt = self.model.dt
        return EgoState(speed=speed, yaw=yaw, accel=(speed - before.speed) / dt, yaw_rate=turn / dt, pedal=u.acc, steer=u.steer)

    def _accelerations(self, cars: Sequence[VehicleState]) -> Dict[int, float]:
        """Each car's acceleration [m/s^2] over the last 3 steps (fewer if it just appeared; 0 if this is its first)."""
        accels = {}
        for car in cars:
            speeds = self._speeds.get(car.actor_id, [])
            accels[car.actor_id] = (speeds[-1] - speeds[0]) / ((len(speeds) - 1) * self.model.dt) if len(speeds) > 1 else 0.0
        return accels

    # ---- the filter ----

    def __call__(self, u_nom: Action, gt: GroundTruthState, obs: Optional[Observation] = None) -> Action:
        if u_nom.index is None:
            raise NotImplementedError("CBFSafetyFilter works on CarDreamer's discrete actions")
        if gt.timestep == 0:
            self.history, self._last, self._speeds = [], None, {}
        self._speeds = {car.actor_id: (self._speeds.get(car.actor_id, []) + [car.speed])[-4:] for car in gt.others}
        cfg, model, dt = self.config, self.model, self.model.dt
        ego, state = gt.ego, self._ego_state(gt)
        pedals = model.pedals(footprint(ego.polygon)[0])  # which of CarDreamer's Audis this episode's ego is
        heading = np.array([math.cos(state.yaw), math.sin(state.yaw)])
        route_wps = obs.instruction.waypoints if obs is not None else np.zeros((0, 3))

        path = RoutePath(ego.position, heading, route_wps[:, :2])
        route = road_polyline(route_wps)

        ego_circles = covering_circles(*footprint(ego.polygon), cfg.n_circles)
        others = TrafficAhead(gt, self._accelerations(gt.others), cfg, model.max_speed)

        # h at x_k, and at x_{k+1} for each candidate action. The car barrier depends on the action only through its
        # acc command (the ego follows the route), the road barrier on both acc and steer.
        h_car_now, backup, stops_in_crossing = self.h_car(path, ego_circles, others, pedals, state, 0.0, 0.0)
        h_road_now = self.h_road(route, ego.position, state)
        candidates = [Action.from_index(i, u_nom.config) for i in range(u_nom.config.n_actions)]
        h_car_next, h_road_next = {}, []
        for u in candidates:
            following = model.step(pedals, state, u.acc, u.steer)
            distance = 0.5 * (state.speed + following.speed) * dt
            if u.acc not in h_car_next:
                h_car_next[u.acc], _, _ = self.h_car(path, ego_circles, others, pedals, following, distance, dt)
            middle = state.yaw + 0.5 * following.yaw_rate * dt
            position = ego.position + distance * np.array([math.cos(middle), math.sin(middle)])
            h_road_next.append(self.h_road(route, position, following))

        # Once braking would leave the ego standing in a crossing, only the go backup keeps it safe, and that one is only
        # true if it is driven: dawdling there ends with the next car arriving first.
        must_go = stops_in_crossing and backup == pedals.go
        car_ok = [h_car_next[u.acc] >= (1 - cfg.gamma_car) * h_car_now - 1e-9 and (u.acc == pedals.go or not must_go) for u in candidates]
        road_ok = [h >= (1 - cfg.gamma_road) * h_road_now - 1e-9 for h in h_road_next]
        cost = [self._distance(u, u_nom) for u in candidates]

        def best(allowed):
            # Closest to u_nom first; among equally close actions, the one that keeps the most clearance.
            return min(allowed, key=lambda i: (cost[i], -h_car_next[candidates[i].acc], -h_road_next[i], i))

        both = [i for i in range(len(candidates)) if car_ok[i] and road_ok[i]]
        car_only = [i for i in range(len(candidates)) if car_ok[i]]
        if both:
            chosen = best(both)
            status = "kept" if chosen == u_nom.index else "changed"
        elif car_only:
            chosen, status = best(car_only), "road_relaxed"
        else:
            # Nothing keeps the car condition: drive the better backup, steering as close to u_nom's as the road allows.
            backups = [i for i, u in enumerate(candidates) if u.acc == backup]
            chosen, status = best([i for i in backups if road_ok[i]] or backups), "infeasible"

        self.history.append(CBFDecision(gt.timestep, h_car_now, h_road_now, u_nom.index, chosen, status))
        u_safe = u_nom if chosen == u_nom.index else candidates[chosen]
        self._last = (gt.timestep, state, u_safe)
        return u_safe

    def note_executed(self, u: Action) -> None:
        """Remember that `u` was executed at the last step instead of this filter's own answer (a shadow run)."""
        timestep, state, _ = self._last
        self._last = (timestep, state, u)

    @staticmethod
    def _distance(u: Action, u_nom: Action) -> float:
        """||u - u_nom||^2 with acc and steer each scaled by its range, so a step in either counts about the same."""
        config = u_nom.config
        acc_range = max(config.discrete_acc) - min(config.discrete_acc)
        steer_range = max(config.discrete_steer) - min(config.discrete_steer)
        return ((u.acc - u_nom.acc) / acc_range) ** 2 + ((u.steer - u_nom.steer) / steer_range) ** 2

    def episode_summary(self) -> Dict[str, float]:
        """This episode's filter statistics, as extra metrics.jsonl values (upstream's eval_stats.py ignores them)."""
        counts = {status: sum(d.status == status for d in self.history) for status in ("road_relaxed", "infeasible")}
        return {
            "cbf/overridden_steps": sum(d.chosen != d.nominal for d in self.history),  # steps where u_safe != u_nom
            "cbf/road_relaxed_steps": counts["road_relaxed"],
            "cbf/infeasible_steps": counts["infeasible"],
            "cbf/min_h_car": min((d.h_car for d in self.history), default=float("nan")),
            "cbf/min_h_road": min((d.h_road for d in self.history), default=float("nan")),
        }
