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
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .actions import Action
from .cbf import EgoModel, distance_to_polyline, road_polyline
from .observation import GroundTruthState, Observation
from .runner import EpisodeLog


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
        raise ValueError(f"cautious braking {brake_backup:.2f} must be < 0 and accelerating {go_backup:.2f} > 0 m/s^2: drive more episodes")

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
