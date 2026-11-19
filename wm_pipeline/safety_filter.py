"""
The safety-filter slot between the planner and env.step() (CLAUDE.md section 6).

A safety filter maps the planner's nominal action, the simulator's ground truth and the current observation to the
action that is actually executed: u_safe = safety_filter(u_nom, gt, obs). The observation is passed because it holds
the instruction l, the route, which a filter needs to know where the road goes.

identity_filter        passes u_nom through, so the pipeline drives exactly like upstream's agent: the "without CBF"
                       baseline.
cbf.CBFSafetyFilter    u_safe = argmin ||u - u_nom||^2 subject to the CBF conditions (Stage 4).
"""

from typing import Callable, Optional

from .actions import Action
from .observation import GroundTruthState, Observation

SafetyFilter = Callable[[Action, GroundTruthState, Optional[Observation]], Action]


def identity_filter(u_nom: Action, gt: GroundTruthState, obs: Optional[Observation] = None) -> Action:
    """Pass u_nom through unchanged."""
    return u_nom
