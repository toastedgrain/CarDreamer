"""
Measure the ego model the CBF needs, on a running CARLA server: drive pedal tests and some episodes of a task with its
pretrained policy and no filter, fit ego_model.EgoModel from them (cbf_calibration.fit_ego_model) and save it as JSON.

    cd ~/projects/CarDreamer
    PYTHONPATH=. python wm_pipeline/scripts/calibrate_cbf.py --task carla_left_turn_hard

First it drives short episodes with fixed pedal commands and no policy: the policy only taps the brake, so nothing else
shows what a held brake does. CarDreamer's ego is a random Audi every episode and each model answers differently, so the
tests go on until each of the three was tested --pedal-tests times. The policy's own episodes (--episodes) add the
steering and normal driving.

It prints, for each car, the fitted response and how well it predicts episodes it has not seen, and how far the car
strays from its route when nobody filters it (so the CBF's road corridor, --cbf-max-offset, can be checked against
normal driving). Every step of all episodes is saved to logdir/cbf_calibration_<task>_<time>.csv before anything is
fitted, so a failed fit never loses the driving. --from-csv fits saved files instead of driving (several files: all of
them together), for example one that failed plus a second run.
"""

import argparse
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from wm_pipeline.carla_env import make_carla_env, run_then_exit
from wm_pipeline.cbf import CBFConfig
from wm_pipeline.cbf_calibration import (
    RouteOffsetRecorder,
    drive_fixed_commands,
    drive_from_log,
    fit_ego_model,
    format_report,
    format_response,
    load_steps_csv,
    response_report,
    save_steps_csv,
)
from wm_pipeline.dreamer_agent import PRETRAINED_CHECKPOINTS, avoid_rtx5080_compile_crash, load_pretrained_agent, pretrained_checkpoint
from wm_pipeline.encoder import DreamerEncoder
from wm_pipeline.planner import DreamerPlanner
from wm_pipeline.runner import run_episode

# (acc command, steps), used in turn. Each starts with the throttle held for 2.5 s or more, because a car that was just
# spawned does not move for the first second. Then come stops and launches, braking from a coast, and quick switches like the
# policy's. The car only drives straight, so an episode may end early (a collision or leaving the lane): that is fine.
PEDAL_TESTS = [
    [(2.0, 30), (-2.0, 12), (2.0, 25), (0.0, 10), (-2.0, 12), (2.0, 15), (-2.0, 10)],
    [(2.0, 35), (0.0, 8), (-2.0, 10), (2.0, 25), (0.0, 10), (-2.0, 10)],
    [(2.0, 25), *[(-2.0, 1), (2.0, 2)] * 5, (-2.0, 10), (2.0, 25), (-2.0, 2), (0.0, 10), (-2.0, 10)],
]
N_CARS = 3  # CARLA 0.9.15's 4-wheeled Audis: a2, tt and etron
MAX_PEDAL_TESTS = 40  # give up waiting for a car that never comes


def print_pedal_test(log):
    """The speed [m/s] before each step, one line per stretch of the same command."""
    start = 0
    while start < log.length:
        acc, end = log.steps[start].u_safe.acc, start
        while end < log.length and log.steps[end].u_safe.acc == acc:
            end += 1
        print(f"  acc {acc:+.0f} from step {start:2d}: " + " ".join(f"{step.gt.ego.speed:.2f}" for step in log.steps[start:end]))
        start = end


def fit_and_save(drives, out):
    model, report = fit_ego_model(drives)
    print(format_report(report))
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"DONE: saved the ego model to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(PRETRAINED_CHECKPOINTS), default="carla_left_turn_hard")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--pedal-tests", type=int, default=5, help="per car model")
    parser.add_argument("--out", type=Path, help="default: logdir/cbf_model_<task>.json, where run_carla_eval.py looks")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--from-csv", type=Path, nargs="+", help="fit these saved files instead of driving (no CARLA needed)")
    args = parser.parse_args()

    out = args.out or Path("logdir") / f"cbf_model_{args.task}.json"
    if out.exists():
        parser.error(f"{out} already exists: delete it or pass --out")
    if args.from_csv:
        fit_and_save([drive for path in args.from_csv for drive in load_steps_csv(path)], out)
        return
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
    tested = Counter()  # car length [m] -> number of pedal tests
    while len(pedal_logs) < MAX_PEDAL_TESTS and (len(tested) < N_CARS or min(tested.values()) < args.pedal_tests):
        i = len(pedal_logs)
        log = drive_fixed_commands(env, PEDAL_TESTS[i % len(PEDAL_TESTS)])
        pedal_logs.append(log)
        save_steps_csv(pedal_logs, raw)
        length = round(drive_from_log(log).length, 1)
        tested[length] += 1
        print(f"pedal test {i + 1}: {length:.1f} m car, {log.length} steps, {log.terminal_reason}; tests per car so far {dict(tested)}", flush=True)
        if i < len(PEDAL_TESTS):  # one of each kind is enough to look at
            print_pedal_test(log)

    recorder, rng, logs = RouteOffsetRecorder(), np.random.default_rng(0), []
    for i in range(args.episodes):
        log = run_episode(env, encoder, planner, safety_filter=recorder, seed=rng)
        logs.append(log)
        save_steps_csv(pedal_logs + logs, raw)  # rewritten after every episode, so a crash keeps the finished ones
        print(f"episode {i + 1}/{args.episodes}: {log.length} steps, {log.terminal_reason}", flush=True)

    print(f"every step is saved in {raw} (the first {len(pedal_logs)} episodes are the pedal tests)")
    print(format_response(response_report(logs)), flush=True)
    offsets = np.asarray(recorder.offsets)
    print(
        f"distance from the route without a filter: median {np.median(offsets):.2f} m, 99% {np.quantile(offsets, 0.99):.2f} m, "
        f"max {offsets.max():.2f} m (the CBF's corridor is {CBFConfig().max_offset} m; CarDreamer ends episodes at 3 m)"
    )
    fit_and_save([drive_from_log(log) for log in pedal_logs + logs], out)


if __name__ == "__main__":
    run_then_exit(main)
