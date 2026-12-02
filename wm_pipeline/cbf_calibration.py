"""
Measuring the ego model the CBF needs (ego_model.EgoModel) from episodes driven on CARLA.

The CBF predicts the ego one step ahead under each candidate action and simulates brake and go backups, so it needs to
know how CarDreamer's commands move the car. acc = +2 means throttle 2/3 and acc = -2 brake 2/3 (carla_base_env.py:
117-125), but the acceleration that gives depends on CARLA's vehicle physics, which we have no formula for. So it is
measured: drive episodes, take the acceleration (speed_{k+1} - speed_k) / dt and the yaw rate (yaw_{k+1} - yaw_k) / dt
of every step, and fit the late-and-gradual responses written out in ego_model.py by least squares. The pedals are
fitted per car (recognized by its length), the steering once for all of them.

A fit is always judged on an episode it has not seen: each episode in turn is predicted by a fit to the
others. The backups use cautious values from those same errors: the brake backup expects weaker braking than predicted
by as much as the weakest fifth of real half-second brakings, and the go backup likewise for accelerating.

response_report() shows the raw response without any model. It is what revealed, on 2026-12-02, that the car answers
late: the first version of this file assumed it answers at once, and measured braking with the wrong sign.
"""

import csv
import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .actions import Action
from .cbf import distance_to_polyline, footprint, road_polyline
from .ego_model import LENGTH_TOLERANCE, EgoModel, PedalResponse, SteeringResponse
from .observation import GroundTruthState, Observation
from .runner import TERMINAL_FLAGS, EpisodeLog, StepRecord

MAX_LAG = 4  # response_report looks this many steps after a command for its effect
MAX_HELD = 8  # ... and this many steps into a held command; later steps are counted with the last one
SETTLE_STEPS = 12  # a car just spawned ignores the pedals for up to 10 steps, so the fits skip the start of each episode
MIN_STEPS = 20  # each car needs this many usable steps of every command ...
MIN_HELD = 6  # ... and this many windows of the brake, and of the throttle, held for HELD_STEPS
HELD_STEPS = 5  # half a second
ERROR_STEPS = (1, 5, 10, 20)  # the report gives the speed error after this many steps
CARRY_GRID = np.arange(0.0, 0.95, 0.05)  # the shares of carry-over tried; the one that fits best is kept
NO_STEERING = SteeringResponse(0.0, 0.0, 0.0)  # for models that only predict speed


@dataclass(frozen=True)
class Drive:
    """One recorded episode, one entry per step. The commands at index k are the ones given in the state at index k."""

    length: float  # the ego's length [m]
    speed: np.ndarray  # [m/s]
    yaw: np.ndarray  # [rad], unwrapped: no jumps at +-180 degrees
    acc: np.ndarray  # acc command
    steer: np.ndarray  # steer command


def drive_from_log(log: EpisodeLog) -> Drive:
    return Drive(
        length=footprint(log.steps[0].gt.ego.polygon)[0],
        speed=np.array([step.gt.ego.speed for step in log.steps]),
        yaw=np.unwrap(np.radians([step.gt.ego.yaw_deg for step in log.steps])),
        acc=np.array([step.u_safe.acc for step in log.steps]),
        steer=np.array([step.u_safe.steer for step in log.steps]),
    )


def fit_ego_model(drives: Sequence[Drive], dt: float = 0.1, cautious: float = 0.2, max_speed: float = 10.0) -> Tuple[EgoModel, Dict]:
    """Fit an EgoModel from recorded driving. Returns it and a report of what it was fitted from and how good it is."""
    steering, steering_report = _fit_steering_with_errors(drives, dt)
    commands = sorted({float(c) for drive in drives for c in drive.acc})
    cars, rows = [], []
    for length in _car_lengths(drives):
        own = [drive for drive in drives if abs(drive.length - length) <= LENGTH_TOLERANCE]
        car, row = _fit_car(length, own, commands, dt, cautious, max_speed)
        cars.append(car)
        rows.append(row)
    return EgoModel(cars=tuple(cars), steering=steering, dt=dt, max_speed=max_speed), {"cars": rows, "steering": steering_report}


def _car_lengths(drives: Sequence[Drive]) -> List[float]:
    """The different car lengths that appear, shortest first."""
    lengths: List[float] = []
    for length in sorted(drive.length for drive in drives):
        if not lengths or length - lengths[-1] > LENGTH_TOLERANCE:
            lengths.append(length)
    return lengths


def _fit_car(length: float, drives: Sequence[Drive], commands: List[float], dt: float, cautious: float, max_speed: float):
    """One car's PedalResponse, with its slacks, and its report row."""
    name = f"the {length:.2f} m car"
    if len(drives) < 2:
        raise ValueError(f"{name} was driven in only one episode, so its fit can't be checked: drive more episodes")
    counts = {c: int(sum(_usable(drive, dt)[0][drive.acc[:-1] == c].sum() for drive in drives)) for c in commands}
    if min(counts.values()) < MIN_STEPS:
        raise ValueError(f"{name} has too few usable steps per acc command ({counts}, need {MIN_STEPS} each): drive more episodes")

    car = _fit_pedals(length, drives, commands, dt)
    errors: Dict[int, List[float]] = {n: [] for n in ERROR_STEPS}
    brake_errors, go_errors = [], []  # how much faster than predicted a held brake left the car, and a held throttle [m/s^2]
    for i, drive in enumerate(drives):
        unseen = _fit_pedals(length, [d for j, d in enumerate(drives) if j != i], commands, dt)
        model = EgoModel(cars=(unseen,), steering=NO_STEERING, dt=dt, max_speed=max_speed)
        for start in range(SETTLE_STEPS + 1, len(drive.speed)):
            if drive.speed[start] > 1.0 and start % 3 == 0:
                for n in ERROR_STEPS:
                    if start + n < len(drive.speed):
                        errors[n].append(_replay(model, drive, start, n) - drive.speed[start + n])
            if start + HELD_STEPS < len(drive.speed):
                held = drive.acc[start : start + HELD_STEPS]
                predicted, real = _replay(model, drive, start, HELD_STEPS), drive.speed[start + HELD_STEPS]
                faster = (real - predicted) / (HELD_STEPS * dt)
                if np.all(held == car.brake) and drive.speed[start] > 1.0:
                    brake_errors.append(faster)
                elif np.all(held == car.go):
                    go_errors.append(faster)
    if min(len(brake_errors), len(go_errors)) < MIN_HELD:
        raise ValueError(
            f"{name} held the brake for half a second only {len(brake_errors)} times and the throttle {len(go_errors)} times"
            f" (need {MIN_HELD} each): drive more episodes"
        )
    car = replace(
        car,
        brake_slack=max(float(np.quantile(brake_errors, 1 - cautious)), 0.0),
        go_slack=min(float(np.quantile(go_errors, cautious)), 0.0),
    )

    model = EgoModel(cars=(car,), steering=NO_STEERING, dt=dt, max_speed=max_speed)
    stopping = model.travel(car, 5.0, 0.0, car.go, car.brake, 100, car.brake_slack)
    going = model.travel(car, 0.0, 0.0, car.brake, car.go, 20, car.go_slack)
    if stopping[-1] > stopping[-2] or going[-1] <= 0:
        raise ValueError(
            f"{name}: with the caution added, holding the brake does not stop it from 5 m/s within 10 s, or holding the throttle"
            f" does not move it within 2 s (carry {car.carry:.2f}, now {car.now}, before {car.before}, drag {car.drag:+.2f},"
            f" slack {car.brake_slack:+.2f} / {car.go_slack:+.2f}): send the CSV instead of using this model"
        )
    row = {
        "length": length,
        "episodes": len(drives),
        "steps": counts,
        "car": car,
        "error": {n: float(np.sqrt(np.mean(np.square(e)))) if e else math.nan for n, e in errors.items()},
        "stop_distance": float(stopping[-1]),
        "go_distance": float(going[-1]),
        "held": (len(brake_errors), len(go_errors)),
    }
    return car, row


def _usable(drive: Drive, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Which steps k the pedal fit may use, and the acceleration over every step. A (nearly) stopped car can't slow down."""
    accel = np.diff(drive.speed) / dt
    use = (drive.speed[:-1] > 0.3) & (drive.speed[1:] > 0.0)
    use[: SETTLE_STEPS + 1] = False  # + 1: step k also needs the acceleration over step k - 1
    return use, accel


def _fit_pedals(length: float, drives: Sequence[Drive], commands: List[float], dt: float) -> PedalResponse:
    """Least squares for acceleration_k = carry * acceleration_{k-1} + now[c_k] + before[c_{k-1}] + drag * speed_k."""
    rows, accel, accel_before = [], [], []
    # before[c] is measured relative to the command nearest 0: with a free value for every command, now and before could
    # trade a constant between them.
    reference = min(commands, key=abs)
    others = [c for c in commands if c != reference]
    for drive in drives:
        use, a = _usable(drive, dt)
        for k in np.flatnonzero(use):
            rows.append([drive.acc[k] == c for c in commands] + [drive.acc[k - 1] == c for c in others] + [drive.speed[k]])
            accel.append(a[k])
            accel_before.append(a[k - 1])
    x, accel, accel_before = np.array(rows, dtype=float), np.array(accel), np.array(accel_before)
    best = None
    for carry in CARRY_GRID:  # a grid keeps carry in [0, 1), which least squares over everything would not
        weights, error = _least_squares(x, accel - carry * accel_before)
        if best is None or error < best[0]:
            best = (error, float(carry), weights)
    _, carry, weights = best
    n = len(commands)
    before = {reference: 0.0, **dict(zip(others, weights[n : n + len(others)].tolist()))}
    return PedalResponse(length=length, carry=carry, now=dict(zip(commands, weights[:n].tolist())), before=before, drag=float(weights[-1]))


def _least_squares(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Weights w minimizing |x w - y|^2 (plus a tiny penalty, so columns without data get 0), and that squared error."""
    w = np.linalg.solve(x.T @ x + 1e-3 * np.eye(x.shape[1]), x.T @ y)
    return w, float(((x @ w - y) ** 2).sum())


def _replay(model: EgoModel, drive: Drive, start: int, n: int) -> float:
    """The speed predicted n steps after `start`, from the recorded state there and the commands really given."""
    speed = drive.speed[start]
    accel = (drive.speed[start] - drive.speed[start - 1]) / model.dt
    for k in range(start, start + n):
        speed, accel = model.next_speed(model.cars[0], speed, accel, drive.acc[k], drive.acc[k - 1])
    return speed


def _fit_steering(drives: Sequence[Drive], dt: float) -> Tuple[SteeringResponse, int]:
    """Least squares for yaw_rate_k = carry * yaw_rate_{k-1} + (now * steer_k + before * steer_{k-1}) * speed_k."""
    x, rate, rate_before = [], [], []
    for drive in drives:
        turn = np.diff(drive.yaw) / dt
        for k in range(SETTLE_STEPS + 1, len(turn)):
            if drive.speed[k] > 1.0:
                x.append([drive.steer[k] * drive.speed[k], drive.steer[k - 1] * drive.speed[k]])
                rate.append(turn[k])
                rate_before.append(turn[k - 1])
    if sum(abs(row[0]) > 1e-6 for row in x) < MIN_STEPS:
        raise ValueError("too few steps with the wheel turned while moving to fit the steering: drive more episodes")
    x, rate, rate_before = np.array(x), np.array(rate), np.array(rate_before)
    best = None
    for carry in CARRY_GRID:
        weights, error = _least_squares(x, rate - carry * rate_before)
        if best is None or error < best[0]:
            best = (error, SteeringResponse(carry=float(carry), now=float(weights[0]), before=float(weights[1])))
    return best[1], len(rate)


def _fit_steering_with_errors(drives: Sequence[Drive], dt: float) -> Tuple[SteeringResponse, Dict]:
    """The steering response, and how far off the heading it predicts for an unseen episode is after half a second."""
    steering, n = _fit_steering(drives, dt)
    errors = []
    for i, drive in enumerate(drives if len(drives) > 1 else []):
        unseen, _ = _fit_steering([d for j, d in enumerate(drives) if j != i], dt)
        turn = np.diff(drive.yaw) / dt
        for start in range(SETTLE_STEPS + 1, len(turn) - HELD_STEPS, 3):
            if drive.speed[start] > 1.0:
                rate, heading = turn[start - 1], 0.0
                for k in range(start, start + HELD_STEPS):
                    rate = unseen.yaw_rate(drive.speed[k], rate, drive.steer[k], drive.steer[k - 1])
                    heading += rate * dt
                errors.append(heading - (drive.yaw[start + HELD_STEPS] - drive.yaw[start]))
    error = math.degrees(float(np.sqrt(np.mean(np.square(errors))))) if errors else math.nan
    return steering, {"steps": n, "steering": steering, "heading_error_deg": error}


def format_report(report: Dict) -> str:
    lines = [f"{len(report['cars'])} different cars found (CarDreamer's ego is a random Audi: three are expected)"]
    for row in report["cars"]:
        car = row["car"]
        steps = ", ".join(f"acc {c:+.0f}: {n}" for c, n in row["steps"].items())
        numbers = ", ".join(f"{c:+.0f}: {car.now[c]:+.2f} now {car.before[c]:+.2f} a step later" for c in sorted(car.now))
        errors = ", ".join(f"{n * 0.1:.1f} s: {e:.2f}" for n, e in row["error"].items())
        lines += [
            f"car {row['length']:.2f} m long: {row['episodes']} episodes, usable steps {steps}; held brake / throttle windows {row['held']}",
            f"  carries over {car.carry:.2f}; acc {numbers}; drag {car.drag:+.2f} per m/s",
            f"  held-out speed error [m/s] after {errors}",
            f"  with caution (brake {car.brake_slack:+.2f}, go {car.go_slack:+.2f} m/s^2): from 5 m/s it stops in {row['stop_distance']:.1f} m;"
            f" from standing it covers {row['go_distance']:.1f} m in 2 s",
        ]
    s = report["steering"]
    lines.append(
        f"steering ({s['steps']} steps): carries over {s['steering'].carry:.2f}, {s['steering'].now:+.3f} now {s['steering'].before:+.3f} a step"
        f" later (x speed x steer); held-out heading error after 0.5 s: {s['heading_error_deg']:.1f} deg"
    )
    return "\n".join(lines)


def response_report(logs: Sequence[EpisodeLog], dt: float = 0.1) -> Dict:
    """
    When does an acc command change the car's speed, and by how much? Two views of the same steps, assuming nothing
    about the car:
    - "lags": for each L, how much of the acceleration over step k + L the command at step k explains (R^2 of one mean
      per command), and the median per command. The L with the largest R^2 ("best_lag") is how late the car answers.
    - "held": the median acceleration over the n-th step since a command started (n = 0 is the step it was given in).
    A stopped car can't slow down, so lags use only steps that start above 0.5 m/s, and so does "held" for coasting and
    braking.
    """
    per_log = []
    for log in logs:
        speed = np.array([step.gt.ego.speed for step in log.steps])
        per_log.append((np.array([step.u_safe.acc for step in log.steps]), speed, np.diff(speed) / dt))
    report: Dict = {"lags": {}, "held": {}}

    for lag in range(MAX_LAG + 1):
        commands, accels = [], []
        for command, speed, accel in per_log:
            for k in range(len(accel) - lag):
                if speed[k + lag] > 0.5:
                    commands.append(command[k])
                    accels.append(accel[k + lag])
        commands, accels = np.asarray(commands), np.asarray(accels)
        medians = {float(c): float(np.median(accels[commands == c])) for c in np.unique(commands)}
        means = {c: accels[commands == c].mean() for c in np.unique(commands)}
        residual = sum(((accels[commands == c] - mean) ** 2).sum() for c, mean in means.items())
        spread = ((accels - accels.mean()) ** 2).sum() if len(accels) else 0.0
        report["lags"][lag] = {"r2": float(1 - residual / spread) if spread > 0 else math.nan, "median": medians, "n": len(accels)}
    report["best_lag"] = max(report["lags"], key=lambda lag: np.nan_to_num(report["lags"][lag]["r2"], nan=-1.0))

    samples: Dict = {}
    for command, speed, accel in per_log:
        held = 0
        for k in range(len(accel)):
            held = held + 1 if k > 0 and command[k] == command[k - 1] else 0
            if command[k] <= 0 and speed[k] <= 0.5:
                continue
            samples.setdefault(float(command[k]), {}).setdefault(min(held, MAX_HELD), []).append(accel[k])
    for c, by_held in sorted(samples.items()):
        report["held"][c] = {n: {"median": float(np.median(a)), "n": len(a)} for n, a in sorted(by_held.items())}
    return report


def format_response(report: Dict) -> str:
    lines = ["How late does the car answer an acc command? (R^2 = share of the acceleration the command explains)"]
    for lag, row in report["lags"].items():
        medians = "  ".join(f"acc {c:+.0f}: {a:+.2f}" for c, a in row["median"].items())
        lines.append(f"  {lag} steps later: R^2 {row['r2']:.2f}   median m/s^2: {medians}   ({row['n']} steps)")
    lines.append(f"  best: {report['best_lag']} steps later")
    lines.append(f"Median acceleration [m/s^2] the n-th step a command is held (n = {MAX_HELD}: that or longer), with the number of steps:")
    for command, by_held in report["held"].items():
        lines.append(f"  acc {command:+.0f}: " + "  ".join(f"n={n}: {row['median']:+.2f} ({row['n']})" for n, row in by_held.items()))
    return "\n".join(lines)


def drive_fixed_commands(env, pattern: Sequence[Tuple[float, int]]) -> EpisodeLog:
    """
    Drive one episode with fixed acc commands and no steering, ignoring any policy: `pattern` is (acc, number of steps)
    pairs. The clean way to see the car's response, because the policy switches commands too often. Stops early if the
    episode ends (nobody is steering or braking for traffic).
    """
    env.reset()
    steer_index = env.action_config.discrete_steer.index(0.0)
    steps = []
    for acc in [acc for acc, n in pattern for _ in range(n)]:
        index = env.action_config.discrete_acc.index(acc) * len(env.action_config.discrete_steer) + steer_index
        u, gt = Action.from_index(index, env.action_config), env.ground_truth()
        _, reward, done, info = env.step(u.env_action)
        flags = {flag: bool(np.any(info[flag])) for flag in TERMINAL_FLAGS if flag in info}
        steps.append(StepRecord(t=len(steps), gt=gt, u_nom=u, u_safe=u, reward=float(reward), done=bool(done), flags=flags))
        if done:
            break
    return EpisodeLog(steps=tuple(steps))


def save_steps_csv(logs: Sequence[EpisodeLog], path) -> None:
    """Every step's executed command and the ego's state before it, so a fit can be redone without driving again."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "t", "acc", "steer", "speed", "yaw_deg", "x", "y", "vx", "vy", "length", "width"])
        for episode, log in enumerate(logs):
            for step in log.steps:
                ego = step.gt.ego
                state = [ego.speed, ego.yaw_deg, *ego.position, *ego.velocity, *footprint(ego.polygon)]
                writer.writerow([episode, step.t, step.u_safe.acc, step.u_safe.steer] + [f"{value:.5f}" for value in state])


def load_steps_csv(path) -> List[Drive]:
    """The episodes save_steps_csv wrote."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "length" not in rows[0]:
        raise ValueError(f"{path} has no car length column (older files lack it), so the cars can't be told apart")
    episodes: Dict[int, List[Dict]] = {}
    for row in rows:
        episodes.setdefault(int(row["episode"]), []).append(row)
    drives = []
    for _, steps in sorted(episodes.items()):
        column = {name: np.array([float(row[name]) for row in steps]) for name in ("speed", "yaw_deg", "acc", "steer")}
        yaw = np.unwrap(np.radians(column["yaw_deg"]))
        drives.append(Drive(float(steps[0]["length"]), column["speed"], yaw, column["acc"], column["steer"]))
    return drives


class RouteOffsetRecorder:
    """
    An identity safety filter that records how far the ego is from its route at each step, the quantity the CBF's
    road barrier limits, so max_offset can be checked against how the policy drives without a filter.
    """

    def __init__(self):
        self.offsets: List[float] = []

    def __call__(self, u_nom: Action, gt: GroundTruthState, obs: Optional[Observation] = None) -> Action:
        route = road_polyline(obs.instruction.waypoints) if obs is not None else None
        if route is not None:
            self.offsets.append(float(distance_to_polyline(gt.ego.position[None], route)[0]))
        return u_nom
