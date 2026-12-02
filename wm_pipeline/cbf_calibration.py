"""
Measuring the ego model the CBF needs (cbf.EgoModel) from episodes driven on CARLA.

The CBF predicts the ego one step ahead under each candidate action and simulates brake and go backups, so it needs to
know how CarDreamer's commands move the car. acc = +2 means throttle 2/3 and acc = -2 brake 2/3 (carla_base_env.py:
117-125), but the acceleration that gives depends on CARLA's vehicle physics, which we have no formula for. So it is
measured: drive episodes with the pretrained policy and no filter, and from every pair of consecutive steps take

    acceleration = (speed_{k+1} - speed_k) / dt       grouped by the acc command executed at step k
    yaw rate     = (yaw_{k+1} - yaw_k) / dt           fitted as yaw_rate_gain * speed_k * steer_k (least squares)

The backups use cautious values: braking weaker than typical (the `1 - cautious` quantile of the braking samples) and
accelerating weaker than typical (the `cautious` quantile), so a backup the CBF counts on is one the car can do.

That grouping assumes a command takes full effect within the step it is given. response_report() checks this: the
first lab run (2026-12-02) measured braking and accelerating with the wrong sign, which is what a late response gives.
"""

import csv
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .actions import Action
from .cbf import EgoModel, distance_to_polyline, road_polyline
from .observation import GroundTruthState, Observation
from .runner import TERMINAL_FLAGS, EpisodeLog, StepRecord

MAX_LAG = 4  # response_report looks this many steps after a command for its effect
MAX_HELD = 8  # ... and this many steps into a held command; later steps are counted with the last one


def fit_ego_model(
    logs: Sequence[EpisodeLog], dt: float = 0.1, cautious: float = 0.2, min_samples: int = 20, max_speed: float = 10.0
) -> Tuple[EgoModel, Dict]:
    """Fit an EgoModel from recorded episodes. Returns it and a report of what it was fitted from."""
    acc, accel, speed, steer, yaw_rate = [], [], [], [], []
    for log in logs:
        for before, after in zip(log.steps[:-1], log.steps[1:]):
            acc.append(before.u_safe.acc)
            speed.append(before.gt.ego.speed)
            accel.append((after.gt.ego.speed - before.gt.ego.speed) / dt)
            steer.append(before.u_safe.steer)
            turn = math.radians(after.gt.ego.yaw_deg - before.gt.ego.yaw_deg)
            yaw_rate.append(math.atan2(math.sin(turn), math.cos(turn)) / dt)  # wrapped to (-pi, pi]: yaw jumps at +-180
    acc, accel, speed, steer, yaw_rate = map(np.asarray, (acc, accel, speed, steer, yaw_rate))
    if len(acc) == 0:
        raise ValueError("no consecutive steps to fit from")

    report: Dict = {"samples": int(len(acc)), "accel": {}}
    typical = {}
    for command in sorted(set(acc.tolist())):
        # A stopped car can't slow down, so coasting and braking are only measured while moving.
        use = (acc == command) & ((speed > 0.5) if command <= 0 else True)
        if use.sum() < min_samples:
            raise ValueError(f"only {int(use.sum())} usable steps with acc = {command} (need {min_samples}): drive more episodes")
        values = accel[use]
        typical[command] = float(np.median(values))
        report["accel"][command] = {
            "n": int(use.sum()),
            "median": typical[command],
            "q10": float(np.quantile(values, 0.1)),
            "q90": float(np.quantile(values, 0.9)),
        }

    brake, go = min(typical), max(typical)
    braking = accel[(acc == brake) & (speed > 1.0)]
    brake_backup = float(np.quantile(braking, 1 - cautious)) if len(braking) >= min_samples else math.nan
    go_backup = float(np.quantile(accel[acc == go], cautious))
    if not brake_backup < 0 or not go_backup > 0:
        raise ValueError(
            f"cautious braking {brake_backup:+.2f} must be < 0 and accelerating {go_backup:+.2f} > 0 m/s^2. The car does not answer"
            " each command with one fixed acceleration in the same step; the response report shows what it does instead"
        )

    turning = speed > 1.0
    x, y = speed[turning] * steer[turning], yaw_rate[turning]
    if (np.abs(x) > 1e-6).sum() < min_samples:
        raise ValueError("too few steering steps while moving to fit the yaw rate: drive more episodes")
    gain = float((x * y).sum() / (x * x).sum())
    residual, spread = ((y - gain * x) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    report.update(
        brake_backup=brake_backup,
        go_backup=go_backup,
        yaw_rate_gain=gain,
        yaw_fit_r2=float(1 - residual / spread) if spread > 0 else math.nan,
        yaw_samples=int(turning.sum()),
    )
    model = EgoModel(accel=typical, brake_backup=brake_backup, go_backup=go_backup, yaw_rate_gain=gain, dt=dt, max_speed=max_speed)
    return model, report


def format_report(report: Dict) -> str:
    lines = [f"fitted from {report['samples']} consecutive steps"]
    for command, row in report["accel"].items():
        lines.append(
            f"  acc {command:+.1f}: median {row['median']:+.2f} m/s^2 (10-90%: {row['q10']:+.2f} to {row['q90']:+.2f}), {row['n']} steps"
        )
    lines.append(f"  brake backup assumes {report['brake_backup']:+.2f} m/s^2, go backup {report['go_backup']:+.2f} m/s^2")
    lines.append(f"  yaw rate = {report['yaw_rate_gain']:+.3f} x speed x steer (R^2 {report['yaw_fit_r2']:.2f}, {report['yaw_samples']} steps)")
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
        writer.writerow(["episode", "t", "acc", "steer", "speed", "yaw_deg", "x", "y", "vx", "vy"])
        for episode, log in enumerate(logs):
            for step in log.steps:
                ego = step.gt.ego
                state = [ego.speed, ego.yaw_deg, *ego.position, *ego.velocity]
                writer.writerow([episode, step.t, step.u_safe.acc, step.u_safe.steer] + [f"{value:.5f}" for value in state])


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
