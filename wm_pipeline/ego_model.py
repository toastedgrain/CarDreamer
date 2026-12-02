"""
How the ego car answers CarDreamer's commands: what the CBF uses to predict it.

The first version assumed a command takes full effect in the step it is given. The lab's driving (2026-12-02) showed
otherwise: the car answers about one 0.1 s step late and then builds up gradually, for the pedals and for the steering.
So the prediction carries over part of the last step's response and lets the last command keep acting:

    acceleration_k = carry * acceleration_{k-1} + now[c_k] + before[c_{k-1}] + drag * speed_k        (c = acc command)
    yaw_rate_k     = carry * yaw_rate_{k-1} + (now * steer_k + before * steer_{k-1}) * speed_k

CarDreamer spawns a random Audi every episode (world_manager.py:145), and they answer the pedals differently, so there
is one PedalResponse per car, recognized by the car's length. Steering was the same for all, so it has one response.
All the numbers are measured on CARLA by scripts/calibrate_cbf.py.
"""

import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np

LENGTH_TOLERANCE = 0.15  # cars whose lengths differ by less than this are the same model [m]


@dataclass(frozen=True)
class PedalResponse:
    """How one car model's speed answers the acc command."""

    length: float  # the car's length [m]: which car this is
    carry: float  # share of the last step's acceleration that carries over, in [0, 1)
    now: Dict[float, float]  # acc command -> the part that acts in the same step [m/s^2]
    before: Dict[float, float]  # acc command -> the part that acts one step later [m/s^2]
    drag: float  # acceleration per m/s of speed [1/s], usually negative
    brake_slack: float = 0.0  # the brake backup expects this much weaker braking than predicted [m/s^2, >= 0]
    go_slack: float = 0.0  # the go backup expects this much weaker accelerating than predicted [m/s^2, <= 0]

    def __post_init__(self):
        # JSON keys are strings; store the commands as floats so lookups by Action.acc work.
        object.__setattr__(self, "now", {float(k): float(v) for k, v in self.now.items()})
        object.__setattr__(self, "before", {float(k): float(v) for k, v in self.before.items()})
        if not 0 <= self.carry < 1:
            raise ValueError(f"carry must be in [0, 1), got {self.carry}")
        if self.brake_slack < 0 or self.go_slack > 0:
            raise ValueError(f"brake_slack must be >= 0 and go_slack <= 0, got {self.brake_slack}, {self.go_slack}")
        if not self.now or set(self.now) != set(self.before):
            raise ValueError(f"now and before need the same acc commands, got {sorted(self.now)} and {sorted(self.before)}")

    @property
    def brake(self) -> float:
        """The acc command the brake backup holds."""
        return min(self.now)

    @property
    def go(self) -> float:
        """The acc command the go backup holds."""
        return max(self.now)

    def acceleration(self, speed: float, accel: float, command: float, previous_command: float) -> float:
        """Acceleration [m/s^2] over the next step, given the last step's acceleration and command."""
        try:
            return self.carry * accel + self.now[float(command)] + self.before[float(previous_command)] + self.drag * speed
        except KeyError as e:
            raise KeyError(f"the ego model does not know acc command {e}: calibrate it on this task") from None


@dataclass(frozen=True)
class SteeringResponse:
    """How the ego's yaw rate answers the steer command."""

    carry: float
    now: float
    before: float

    def yaw_rate(self, speed: float, yaw_rate: float, steer: float, previous_steer: float) -> float:
        """Yaw rate [rad/s] over the next step (CARLA's yaw convention)."""
        return self.carry * yaw_rate + (self.now * steer + self.before * previous_steer) * speed


@dataclass(frozen=True)
class EgoState:
    """What the prediction needs to know about the ego. The last four fields are over, or given in, the last step."""

    speed: float  # [m/s]
    yaw: float  # [rad]
    accel: float = 0.0  # [m/s^2]
    yaw_rate: float = 0.0  # [rad/s]
    pedal: float = 0.0  # acc command
    steer: float = 0.0  # steer command


@dataclass(frozen=True)
class EgoModel:
    cars: Tuple[PedalResponse, ...]
    steering: SteeringResponse
    dt: float = 0.1  # seconds per env step (fixed_delta_seconds in common.yaml)
    max_speed: float = 10.0  # no prediction goes above this [m/s]

    def pedals(self, length: float) -> PedalResponse:
        """The response of the car that is `length` m long."""
        nearest = min(self.cars, key=lambda car: abs(car.length - length))
        if abs(nearest.length - length) > LENGTH_TOLERANCE:
            known = ", ".join(f"{car.length:.2f}" for car in self.cars)
            raise KeyError(f"no ego model for a {length:.2f} m long car (known: {known} m): calibrate again with more episodes")
        return nearest

    def next_speed(
        self, pedals: PedalResponse, speed: float, accel: float, command: float, previous_command: float, slack: float = 0.0
    ) -> Tuple[float, float]:
        """
        (speed, acceleration) after one step. `slack` is added to the acceleration but not carried over, so it changes
        the speed by exactly slack * time. A car that reaches speed 0 stays there instead of reversing.
        """
        accel_next = pedals.acceleration(speed, accel, command, previous_command)
        unclipped = speed + (accel_next + slack) * self.dt
        speed_next = min(max(unclipped, 0.0), self.max_speed)
        if speed_next != unclipped:
            accel_next = (speed_next - speed) / self.dt  # what really happened, for the next step to carry over
        return speed_next, accel_next

    def travel(
        self, pedals: PedalResponse, speed: float, accel: float, previous_command: float, command: float, n_steps: int, slack: float = 0.0
    ) -> np.ndarray:
        """Distance travelled [m] after 0..n_steps steps of holding `command`. Shape (n_steps + 1,)."""
        s = np.zeros(n_steps + 1)
        for k in range(n_steps):
            speed_next, accel = self.next_speed(pedals, speed, accel, command, previous_command, slack)
            s[k + 1] = s[k] + 0.5 * (speed + speed_next) * self.dt
            speed, previous_command = speed_next, command
        return s

    def step(self, pedals: PedalResponse, state: EgoState, pedal: float, steer: float) -> EgoState:
        """The ego one step later, if it is given this acc command and steer command now."""
        speed, accel = self.next_speed(pedals, state.speed, state.accel, pedal, state.pedal)
        yaw_rate = self.steering.yaw_rate(state.speed, state.yaw_rate, steer, state.steer)
        return EgoState(speed=speed, yaw=state.yaw + yaw_rate * self.dt, accel=accel, yaw_rate=yaw_rate, pedal=pedal, steer=steer)

    def save(self, path) -> None:
        pathlib.Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")  # JSON turns the float keys into strings

    @classmethod
    def load(cls, path) -> "EgoModel":
        data = json.loads(pathlib.Path(path).read_text())
        if "cars" not in data:
            raise ValueError(f"{path} is an old ego model: delete it and calibrate again (scripts/calibrate_cbf.py)")
        cars = tuple(PedalResponse(**car) for car in data["cars"])
        return cls(cars=cars, steering=SteeringResponse(**data["steering"]), dt=data["dt"], max_speed=data["max_speed"])
