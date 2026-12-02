"""
Measure the ego model the CBF needs, on a running CARLA server: drive some episodes of a task with its pretrained
policy and no filter, fit cbf.EgoModel from them (cbf_calibration.fit_ego_model) and save it as JSON.

    cd ~/projects/CarDreamer
    PYTHONPATH=. python wm_pipeline/scripts/calibrate_cbf.py --task carla_left_turn_hard

It prints the measured accelerations and yaw-rate fit, and how far the car strays from its route when nobody filters
it (so the CBF's road corridor, --cbf-max-offset, can be checked against normal driving). About 10 episodes are enough.

First it drives two short episodes with fixed pedal commands and no policy, and prints the speed at every step: the
plainest view of how the car answers a command. Every step of all episodes is saved to
logdir/cbf_calibration_<task>_<time>.csv before anything is fitted, so a failed fit never loses the driving.
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np

from wm_pipeline.carla_env import make_carla_env, run_then_exit
from wm_pipeline.cbf import CBFConfig
from wm_pipeline.cbf_calibration import (
    RouteOffsetRecorder,
    drive_fixed_commands,
    fit_ego_model,
    format_report,
    format_response,
    response_report,
    save_steps_csv,
)
from wm_pipeline.dreamer_agent import PRETRAINED_CHECKPOINTS, avoid_rtx5080_compile_crash, load_pretrained_agent, pretrained_checkpoint
from wm_pipeline.encoder import DreamerEncoder
from wm_pipeline.planner import DreamerPlanner
from wm_pipeline.runner import run_episode

# (acc command, steps): hold each pedal long enough to see its effect settle, then switch every step like the policy does.
PEDAL_TEST = [(2.0, 15), (-2.0, 10), (2.0, 10), *[(2.0, 1), (-2.0, 1)] * 8, (0.0, 10), (-2.0, 10)]


def print_pedal_test(log):
    """The speed before each step, one line per stretch of the same command."""
    start = 0
    while start < log.length:
        acc, end = log.steps[start].u_safe.acc, start
        while end < log.length and log.steps[end].u_safe.acc == acc:
            end += 1
        print(f"  acc {acc:+.0f} from step {start:2d}: " + " ".join(f"{step.gt.ego.speed:.2f}" for step in log.steps[start:end]))
        start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(PRETRAINED_CHECKPOINTS), default="carla_left_turn_hard")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--out", type=Path, help="default: logdir/cbf_model_<task>.json, where run_carla_eval.py looks")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()

    out = args.out or Path("logdir") / f"cbf_model_{args.task}.json"
    if out.exists():
        parser.error(f"{out} already exists: delete it or pass --out")
    if not pretrained_checkpoint(args.task, args.checkpoint).is_file():
        parser.error(f"no checkpoint for {args.task}: download {PRETRAINED_CHECKPOINTS[args.task][0]} first")

    avoid_rtx5080_compile_crash()
    warnings.filterwarnings("ignore", ".*truncated to dtype int32.*")
    env = make_carla_env(args.task, carla_port=args.port)
    agent, _ = load_pretrained_agent(args.task, args.checkpoint, args.sha256)
    encoder, planner = DreamerEncoder(agent), DreamerPlanner(agent, action_config=env.action_config)

    raw = Path("logdir") / f"cbf_calibration_{args.task}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    pedal_logs = []
    for i in range(2):
        pedal_logs.append(drive_fixed_commands(env, PEDAL_TEST))
        save_steps_csv(pedal_logs, raw)
        print(f"pedal test {i + 1}/2: {pedal_logs[-1].length} steps, speed [m/s] before each step:", flush=True)
        print_pedal_test(pedal_logs[-1])

    recorder, rng, logs = RouteOffsetRecorder(), np.random.default_rng(0), []
    for i in range(args.episodes):
        log = run_episode(env, encoder, planner, safety_filter=recorder, seed=rng)
        logs.append(log)
        save_steps_csv(pedal_logs + logs, raw)  # rewritten after every episode, so a crash keeps the finished ones
        print(f"episode {i + 1}/{args.episodes}: {log.length} steps, {log.terminal_reason}", flush=True)

    print(f"every step is saved in {raw} (episodes 0 and 1 are the pedal test)")
    print(format_response(response_report(logs)), flush=True)
    model, report = fit_ego_model(logs)
    print(format_report(report))
    offsets = np.asarray(recorder.offsets)
    print(
        f"distance from the route without a filter: median {np.median(offsets):.2f} m, 99% {np.quantile(offsets, 0.99):.2f} m, "
        f"max {offsets.max():.2f} m (the CBF's corridor is {CBFConfig().max_offset} m; CarDreamer ends episodes at 3 m)"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"DONE: saved the ego model to {out}")


if __name__ == "__main__":
    run_then_exit(main)
