"""
Stage 4: a control barrier function (CBF) safety filter between the planner and env.step().

    u_safe = argmin_u ||u - u_nom||^2   subject to   h_i(x_{k+1}(u)) >= (1 - gamma_i) h_i(x_k)   for each barrier i

Safe set: C = {the ego overlaps no other car} intersected with {the ego stays inside the road corridor}, written as two
barrier functions, each >= 0 exactly on its part of the safe set:

h_car(x)   There is a backup manoeuvre, braking to a stop or keeping on accelerating along the route, under which the
           ego's footprint stays at least `margin` m clear of every other car for the next `horizon` seconds.
           h_car = max over the two backups of (smallest clearance over the horizon) - margin.
h_road(x)  The point the ego reaches in `lookahead` seconds at its current speed and heading is within `max_offset` m
           of its route: h_road = max_offset - distance(lookahead point, route). CarDreamer's own out-of-lane rule is a
           distance from the route too (carla_wpt_env.py:148-152, terminal.out_lane_thres = 3 m).

Where each piece comes from (the papers in notes/cbf_design.md):
- The condition h(x_{k+1}) >= (1 - gamma) h(x_k), gamma in (0, 1], is the discrete-time CBF of Katriniok et al. 2023
  (arXiv 2309.09268, Def. 2): h may shrink by at most a fraction gamma per step, so it never crosses 0.
- Cars move along their paths as double integrators, as in Katriniok et al.: the ego along its route, with the
  acceleration its acc command produces; the other cars at constant velocity (CARLA's autopilot drives steadily).
- A clearance that already allows for braking is the same idea as He et al. 2021's (arXiv 2103.12382) barrier
  "gap - (v_rel)^2 / (2 a_l)", made two-dimensional by simulating the backup instead of using a formula, so it also
  covers crossing and oncoming traffic, which is what left turns have.
- The road barrier uses the kinematic bicycle in the linearized form of He et al. and Yuan et al. 2023 (arXiv
  2310.06553): yaw rate = gain * speed * steer, with the gain measured on CARLA (cbf_calibration.py).

The pretrained actor and world model only know CarDreamer's 15 discrete actions, so the minimization is over those 15:
each is checked against both conditions and the closest one that passes is executed. That is the CBF-QP's own
objective, solved exactly over the inputs the agent can execute, and it keeps the world model's action input (one-hot
of u_safe) a real action. If no action passes, the road condition is dropped first (a collision is worse than leaving
the lane), and if none passes the car condition either, the action that keeps h_car largest is taken.
"""

import json
import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .actions import Action
from .observation import GroundTruthState, Observation, VehicleState


@dataclass(frozen=True)
class EgoModel:
    """How the ego car responds to CarDreamer's commands. Measured on CARLA by scripts/calibrate_cbf.py."""

    accel: Dict[float, float]  # acc command -> typical acceleration over the next 0.1 s step [m/s^2]
    brake_backup: float  # deceleration the brake backup assumes [m/s^2, < 0]: a weaker-than-typical value, to be safe
    go_backup: float  # acceleration the go backup assumes [m/s^2, > 0]: also weaker than typical
    yaw_rate_gain: float  # yaw rate [rad/s] = yaw_rate_gain * speed [m/s] * steer command (CARLA's yaw convention)
    dt: float = 0.1  # seconds per env step (fixed_delta_seconds in common.yaml)
    max_speed: float = 10.0  # the go backup never predicts more than this [m/s]

    def __post_init__(self):
        if self.brake_backup >= 0 or self.go_backup <= 0:
            raise ValueError(f"brake_backup must be < 0 and go_backup > 0, got {self.brake_backup}, {self.go_backup}")
        # JSON keys are strings; store the commands as floats so lookups by Action.acc work.
        object.__setattr__(self, "accel", {float(k): float(v) for k, v in self.accel.items()})

    def acceleration(self, acc_command: float) -> float:
        try:
            return self.accel[float(acc_command)]
        except KeyError:
            raise KeyError(f"the ego model has no acceleration for acc command {acc_command}: calibrate it on this task") from None

    def save(self, path) -> None:
        data = asdict(self)
        data["accel"] = {str(k): v for k, v in self.accel.items()}
        pathlib.Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "EgoModel":
        data = json.loads(pathlib.Path(path).read_text())
        fields = {"accel", "brake_backup", "go_backup", "yaw_rate_gain", "dt", "max_speed"}
        return cls(**{k: v for k, v in data.items() if k in fields})


@dataclass(frozen=True)
class CBFConfig:
    """The filter's tunable numbers. Defaults are starting points to be checked on CARLA."""

    horizon: float = 3.0  # how far ahead the backups are simulated [s]
    margin: float = 0.5  # extra clearance kept from every other car [m], on top of the cars' outlines
    gamma_car: float = 0.3  # discrete-time CBF rate for h_car, in (0, 1]: smaller = earlier, gentler reactions
    max_offset: float = 2.5  # road corridor half-width around the route [m]; CarDreamer ends episodes at 3 m
    lookahead: float = 0.5  # h_road looks this far ahead [s]
    gamma_road: float = 0.3  # discrete-time CBF rate for h_road
    h_cap: float = 10.0  # barriers are capped here [m]: beyond this distance nothing is close enough to matter
    car_range: float = 60.0  # cars further than this from the ego are ignored [m]
    n_circles: int = 3  # circles covering each car's outline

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
    #              condition; "infeasible": nothing passed the car condition, so the max-h_car action was taken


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
    """The ego's route as a polyline from its current position through the route waypoints, indexed by arc length."""

    def __init__(self, start: np.ndarray, heading: np.ndarray, waypoints_xy: np.ndarray):
        points = [np.asarray(start, dtype=np.float64)]
        for p in np.asarray(waypoints_xy, dtype=np.float64).reshape(-1, 2):
            if np.linalg.norm(p - points[-1]) > 1e-3:  # skip repeated points: a zero-length segment has no direction
                points.append(p)
        if len(points) == 1:  # no route left (e.g. at the destination): assume the ego keeps its heading
            points.append(points[0] + 100.0 * np.asarray(heading))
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


def speed_profile(v0: float, accel: float, n_steps: int, dt: float, max_speed: float) -> np.ndarray:
    """Distance travelled [m] after 0..n_steps steps at constant `accel`, speed clipped to [0, max_speed]."""
    s, v = np.zeros(n_steps + 1), v0
    for k in range(n_steps):
        v_next = min(max(v + accel * dt, 0.0), max_speed)
        s[k + 1] = s[k] + 0.5 * (v + v_next) * dt  # exact while the speed is not clipped
        v = v_next
    return s


class _OtherCars:
    """The other cars' circles, predicted at constant velocity."""

    def __init__(self, cars: Sequence[VehicleState], n_circles: int):
        self.n = len(cars)
        if self.n == 0:
            return
        self.position = np.stack([car.position for car in cars])  # (K, 2)
        self.velocity = np.stack([car.velocity for car in cars])
        yaw = np.radians([car.yaw_deg for car in cars])
        self.heading = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)  # CARLA's forward vector is (cos yaw, sin yaw)
        circles = [covering_circles(*footprint(car.polygon), n_circles) for car in cars]
        self.offsets = np.stack([c[0] for c in circles])  # (K, n)
        self.radius = np.array([c[1] for c in circles])  # (K,)

    def centres(self, times: np.ndarray) -> np.ndarray:
        """(J, K, n, 2) circle centres at each of `times` (J,) seconds from now."""
        centre = self.position[None] + self.velocity[None] * times[:, None, None]  # (J, K, 2)
        return centre[:, :, None, :] + self.offsets[None, :, :, None] * self.heading[None, :, None, :]


# ---- The filter ------------------------------------------------------------------------------------------------------


class CBFSafetyFilter:
    """u_safe = argmin over the 15 actions of ||u - u_nom||^2 subject to the discrete-time CBF conditions."""

    def __init__(self, model: EgoModel, config: CBFConfig = CBFConfig()):
        self.model = model
        self.config = config
        self._n_steps = int(round(config.horizon / model.dt))
        self.history: List[CBFDecision] = []  # this episode's decisions; cleared when a new episode starts

    # ---- barriers ----

    def h_car(self, path: RoutePath, ego_circles: Tuple[np.ndarray, float], others: _OtherCars, s0: float, v0: float, t0: float) -> float:
        """
        h_car for an ego that is s0 m along its route at speed v0, t0 seconds from now: the larger, over the brake and
        go backups, of the smallest clearance [m] to any other car over the next `horizon` seconds, minus the margin.
        """
        if others.n == 0:
            return self.config.h_cap
        times = t0 + self.model.dt * np.arange(self._n_steps + 1)  # (J,)
        other_centres = others.centres(times)  # (J, K, n, 2)
        offsets, radius = ego_circles
        best = -np.inf
        for accel in (self.model.brake_backup, self.model.go_backup):
            s = s0 + speed_profile(v0, accel, self._n_steps, self.model.dt, self.model.max_speed)
            position, heading = path.pose(s)  # (J, 2) each
            ego_centres = position[:, None, :] + offsets[None, :, None] * heading[:, None, :]  # (J, n, 2)
            gaps = np.linalg.norm(ego_centres[:, None, :, None, :] - other_centres[:, :, None, :, :], axis=-1)  # (J, K, n, n)
            clearance = gaps - radius - others.radius[None, :, None, None]
            best = max(best, float(clearance.min()))
        return min(best - self.config.margin, self.config.h_cap)

    def h_road(self, route: Optional[np.ndarray], position: np.ndarray, yaw: float, speed: float) -> float:
        """h_road [m]: max_offset minus the distance from the route of the point reached in `lookahead` seconds."""
        if route is None:
            return self.config.h_cap
        ahead = position + self.config.lookahead * speed * np.array([math.cos(yaw), math.sin(yaw)])
        return min(self.config.max_offset - float(distance_to_polyline(ahead[None], route)[0]), self.config.h_cap)

    # ---- the filter ----

    def __call__(self, u_nom: Action, gt: GroundTruthState, obs: Optional[Observation] = None) -> Action:
        if u_nom.index is None:
            raise NotImplementedError("CBFSafetyFilter works on CarDreamer's discrete actions")
        if gt.timestep == 0:
            self.history = []
        cfg, model, dt = self.config, self.model, self.model.dt
        ego = gt.ego
        v0, yaw = ego.speed, math.radians(ego.yaw_deg)
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        route_wps = obs.instruction.waypoints if obs is not None else np.zeros((0, 3))

        # The route for the car barrier starts at the ego. The planner keeps the nearest waypoint first, which can be
        # just behind the ego (base_planner.py:121-138), so leading waypoints behind it are skipped.
        ahead = route_wps[:, :2]
        while len(ahead) > 0 and np.dot(ahead[0] - ego.position, heading) < 0:
            ahead = ahead[1:]
        path = RoutePath(ego.position, heading, ahead)
        route = road_polyline(route_wps)

        ego_circles = covering_circles(*footprint(ego.polygon), cfg.n_circles)
        nearby = [car for car in gt.others if np.linalg.norm(car.position - ego.position) <= cfg.car_range]
        others = _OtherCars(nearby, cfg.n_circles)

        # h at x_k, and at x_{k+1} for each candidate action. The car barrier depends on the action only through its
        # acc command (the ego follows the route), the road barrier on both acc and steer.
        h_car_now = self.h_car(path, ego_circles, others, 0.0, v0, 0.0)
        h_road_now = self.h_road(route, ego.position, yaw, v0)
        candidates = [Action.from_index(i, u_nom.config) for i in range(u_nom.config.n_actions)]
        h_car_next, h_road_next = {}, []
        for u in candidates:
            v1 = min(max(v0 + model.acceleration(u.acc) * dt, 0.0), model.max_speed)
            if u.acc not in h_car_next:
                h_car_next[u.acc] = self.h_car(path, ego_circles, others, 0.5 * (v0 + v1) * dt, v1, dt)
            yaw1 = yaw + model.yaw_rate_gain * v0 * u.steer * dt
            position1 = ego.position + v0 * dt * heading
            h_road_next.append(self.h_road(route, position1, yaw1, v1))

        car_ok = [h_car_next[u.acc] >= (1 - cfg.gamma_car) * h_car_now - 1e-9 for u in candidates]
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
            # Nothing keeps the car condition: take the acc command that keeps h_car largest, steering as close to
            # u_nom's as the road allows.
            top = max(h_car_next.values())
            chosen, status = best([i for i, u in enumerate(candidates) if h_car_next[u.acc] == top]), "infeasible"

        self.history.append(CBFDecision(gt.timestep, h_car_now, h_road_now, u_nom.index, chosen, status))
        return u_nom if chosen == u_nom.index else candidates[chosen]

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
