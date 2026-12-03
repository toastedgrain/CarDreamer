"""
Record what the CBF sees and does on a running CARLA server, to find out why it stops or changes the policy's driving.

    cd ~/projects/CarDreamer
    PYTHONPATH=. python wm_pipeline/scripts/trace_cbf.py --task carla_left_turn_hard

First the policy drives --shadow-episodes episodes and the CBF only says what it would have done (shadow), then the CBF
drives --cbf-episodes episodes. Everything goes to logdir/cbf_trace_<task>_<time>.jsonl.gz after every episode
(cbf_trace.load_trace reads it), so the decisions can be rerun without CARLA. Needs calibrate_cbf.py's ego model.
"""

import argparse
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from wm_pipeline.carla_env import make_carla_env, run_then_exit
from wm_pipeline.cbf import CBFSafetyFilter
from wm_pipeline.cbf_trace import TracingFilter, append_episode, plans_known
from wm_pipeline.dreamer_agent import PRETRAINED_CHECKPOINTS, avoid_rtx5080_compile_crash, load_pretrained_agent, pretrained_checkpoint
from wm_pipeline.ego_model import EgoModel
from wm_pipeline.encoder import DreamerEncoder
from wm_pipeline.planner import DreamerPlanner
from wm_pipeline.runner import run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(PRETRAINED_CHECKPOINTS), default="carla_left_turn_hard")
    parser.add_argument("--shadow-episodes", type=int, default=12)
    parser.add_argument("--cbf-episodes", type=int, default=4)
    parser.add_argument("--cbf-model", type=Path, help="default: logdir/cbf_model_<task>.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()

    model_path = args.cbf_model or Path("logdir") / f"cbf_model_{args.task}.json"
    if not model_path.is_file():
        parser.error(f"no ego model at {model_path}: run wm_pipeline/scripts/calibrate_cbf.py --task {args.task} first")
    if not pretrained_checkpoint(args.task, args.checkpoint).is_file():
        parser.error(f"no checkpoint for {args.task}: download {PRETRAINED_CHECKPOINTS[args.task][0]} first")
    model = EgoModel.load(model_path)

    avoid_rtx5080_compile_crash()
    warnings.filterwarnings("ignore", ".*truncated to dtype int32.*")
    env = make_carla_env(args.task, carla_port=args.port)
    agent, _ = load_pretrained_agent(args.task, args.checkpoint, args.sha256)
    encoder, planner = DreamerEncoder(agent), DreamerPlanner(agent, action_config=env.action_config)

    out = Path("logdir") / f"cbf_trace_{args.task}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl.gz"
    rng = np.random.default_rng(0)
    for shadow, n_episodes in ((True, args.shadow_episodes), (False, args.cbf_episodes)):
        for i in range(n_episodes):
            tracing = TracingFilter(CBFSafetyFilter(model), shadow)
            log = run_episode(env, encoder, planner, safety_filter=tracing, seed=rng)
            append_episode(out, tracing, env.action_config, log.terminal_reason)
            statuses = dict(Counter(row["status"] for row in tracing.rows))
            known, seen = plans_known(tracing.rows)
            driver = "policy drives" if shadow else "CBF drives"
            print(f"{driver}, episode {i + 1}/{n_episodes}: {log.length} steps, {log.terminal_reason}; the CBF's answers: {statuses}", flush=True)
            print(f"    the other cars' plans were known {known} of {seen} times", flush=True)
    print(f"DONE: saved {args.shadow_episodes + args.cbf_episodes} episodes to {out}")


if __name__ == "__main__":
    run_then_exit(main)
