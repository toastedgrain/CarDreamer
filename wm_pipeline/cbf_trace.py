"""
Record everything the CBF safety filter sees and does, step by step, so its decisions can be rerun and studied on the
laptop without CARLA.

TracingFilter(cbf, shadow=False)  the CBF drives, as in a normal run
TracingFilter(cbf, shadow=True)   the policy drives, and the CBF only says what it would have done. This shows which of
                                  the policy's own successful crossings the CBF would have stopped.

append_episode saves an episode, load_trace reads the file back, filter_inputs rebuilds what the filter was called with.
"""

import gzip
import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from .actions import Action, ActionConfig
from .cbf import CBFSafetyFilter
from .observation import BEV_SHAPE, GroundTruthState, Observation, RouteInstruction, VehicleState


def _car_to_list(car: VehicleState) -> List[float]:
    values = [*car.position, car.yaw_deg, *car.velocity, *car.polygon.ravel()]
    return [car.actor_id] + [round(float(value), 5) for value in values]


def _car_from_list(values: List[float]) -> VehicleState:
    numbers = np.array(values[1:], dtype=np.float64)
    return VehicleState(int(values[0]), numbers[0:2], float(numbers[2]), numbers[3:5], numbers[5:13].reshape(4, 2))


class TracingFilter:
    """A safety filter that runs a CBFSafetyFilter and keeps one row per step of the current episode."""

    def __init__(self, cbf: CBFSafetyFilter, shadow: bool):
        self.cbf = cbf
        self.shadow = shadow
        self.rows: List[Dict] = []

    def __call__(self, u_nom: Action, gt: GroundTruthState, obs: Optional[Observation] = None) -> Action:
        if gt.timestep == 0:
            self.rows = []
        proposed = self.cbf(u_nom, gt, obs)
        executed = proposed
        if self.shadow:
            executed = u_nom
            self.cbf.note_executed(u_nom)
        decision = self.cbf.history[-1]
        route = obs.instruction.waypoints if obs is not None else np.zeros((0, 3))
        self.rows.append(
            {
                "t": gt.timestep,
                "nominal": u_nom.index,
                "proposed": proposed.index,
                "executed": executed.index,
                "status": decision.status,
                "h_car": decision.h_car,
                "h_road": decision.h_road,
                "ego": _car_to_list(gt.ego),
                "others": [_car_to_list(car) for car in gt.others],
                "route": np.round(route, 5).tolist(),
            }
        )
        return executed


def append_episode(path, tracing: TracingFilter, actions: ActionConfig, reason: Optional[str]) -> None:
    """Add the episode `tracing` just recorded to the file, as one line. Earlier episodes stay, so a crash keeps them."""
    episode = {
        "shadow": tracing.shadow,
        "reason": reason,
        "discrete_acc": list(actions.discrete_acc),
        "discrete_steer": list(actions.discrete_steer),
        "steps": tracing.rows,
    }
    with gzip.open(pathlib.Path(path), "at", encoding="utf-8") as f:
        f.write(json.dumps(episode) + "\n")


def load_trace(path) -> List[Dict]:
    """The episodes append_episode saved."""
    with gzip.open(pathlib.Path(path), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def filter_inputs(episode: Dict, row: Dict) -> Tuple[Action, GroundTruthState, Observation]:
    """(u_nom, gt, obs) as the filter got them at this step. The camera image is blank: the CBF never looks at it."""
    actions = ActionConfig(discrete_acc=tuple(episode["discrete_acc"]), discrete_steer=tuple(episode["discrete_steer"]))
    gt = GroundTruthState(row["t"], _car_from_list(row["ego"]), tuple(_car_from_list(car) for car in row["others"]))
    obs = Observation(bev=np.zeros(BEV_SHAPE, np.uint8), instruction=RouteInstruction.from_waypoints(row["route"]))
    return Action.from_index(row["nominal"], actions), gt, obs
