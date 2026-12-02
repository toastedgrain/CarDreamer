"""
Run our pipeline on real CARLA with a task's pretrained checkpoint, without a safety filter (Steps 9 and 11) or with
the CBF (Stage 4). Needs a running CARLA server.

    cd ~/projects/CarDreamer
    # No filter: every latent and action is checked against upstream's policy
    PYTHONPATH=. python wm_pipeline/scripts/run_carla_eval.py --task carla_lane_merge --logdir ./logdir/runner_lane_merge
    # The CBF: measure the ego model once with scripts/calibrate_cbf.py, then
    PYTHONPATH=. python wm_pipeline/scripts/run_carla_eval.py --task carla_left_turn_hard --safety-filter cbf --logdir ./logdir/cbf_left_turn_hard
    # Either way, score it with upstream's tool
    python dreamerv3/eval_stats.py --logdir <the logdir>

--task picks the env and, unless --checkpoint and --sha256 say otherwise, the task's pretrained checkpoint in
~/checkpoints/cardreamer/ and the SHA-256 Hugging Face publishes for it (dreamer_agent.PRETRAINED_CHECKPOINTS).
The other defaults match upstream's eval: 50,000 steps, with the `small` model in float16 on the GPU.
The logdir also gets run_config.json: the task, checkpoint, filter and every CBF setting the run used.

Without a filter it stops at the first step where our latent or action differs from upstream's. With the CBF there is
no such check: once the CBF changes an action, the car is where upstream's policy never drove it.
Ctrl+C is safe: finished episodes are saved.
"""

import argparse
import dataclasses
import json
import warnings
from pathlib import Path

from wm_pipeline.carla_env import make_carla_env, run_then_exit
from wm_pipeline.cbf import CBFConfig, CBFSafetyFilter
from wm_pipeline.compare_upstream import run_comparison, run_with_safety_filter
from wm_pipeline.dreamer_agent import PRETRAINED_CHECKPOINTS, avoid_rtx5080_compile_crash, load_pretrained_agent, pretrained_checkpoint
from wm_pipeline.ego_model import EgoModel
from wm_pipeline.encoder import DreamerEncoder
from wm_pipeline.planner import DreamerPlanner


def default_ego_model_path(task: str) -> Path:
    """Where scripts/calibrate_cbf.py saves the ego model for `task` by default."""
    return Path("logdir") / f"cbf_model_{task}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logdir", type=Path, required=True, help="where to write metrics.jsonl; must not already have one")
    parser.add_argument("--task", choices=sorted(PRETRAINED_CHECKPOINTS), default="carla_right_turn_hard")
    parser.add_argument("--checkpoint", type=Path, help="default: the task's file in ~/checkpoints/cardreamer/")
    parser.add_argument("--sha256", help="default: the SHA-256 Hugging Face publishes for the task's checkpoint")
    parser.add_argument("--steps", type=int, default=50000, help="upstream's eval.py runs 50,000")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--safety-filter", choices=["identity", "cbf"], default="identity")
    parser.add_argument("--cbf-model", type=Path, help="the ego model JSON (default: logdir/cbf_model_<task>.json, from calibrate_cbf.py)")
    for field in dataclasses.fields(CBFConfig):  # one flag per CBF setting, e.g. --cbf-margin 0.5
        parser.add_argument(f"--cbf-{field.name.replace('_', '-')}", type=type(field.default), default=field.default, help=f"default {field.default}")
    args = parser.parse_args()

    # Everything that can be checked without CARLA is checked first: connecting and loading the map takes a while.
    checkpoint = pretrained_checkpoint(args.task, args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"no checkpoint at {checkpoint}: download {PRETRAINED_CHECKPOINTS[args.task][0]} first, or pass --checkpoint")
    if (args.logdir / "metrics.jsonl").exists():
        parser.error(f"{args.logdir} already has a metrics.jsonl: pick a new --logdir")
    run_config = {"task": args.task, "checkpoint": str(checkpoint), "steps": args.steps, "safety_filter": args.safety_filter}
    if args.safety_filter == "cbf":
        model_path = args.cbf_model or default_ego_model_path(args.task)
        if not model_path.is_file():
            parser.error(f"no ego model at {model_path}: run wm_pipeline/scripts/calibrate_cbf.py --task {args.task} first, or pass --cbf-model")
        try:
            cbf_config = CBFConfig(**{f.name: getattr(args, f"cbf_{f.name}") for f in dataclasses.fields(CBFConfig)})
            ego_model = EgoModel.load(model_path)
        except (ValueError, TypeError, KeyError) as e:
            parser.error(f"bad CBF setting or ego model ({model_path}): {e}")
        safety_filter = CBFSafetyFilter(ego_model, cbf_config)
        run_config.update(cbf_model=str(model_path), cbf_config=dataclasses.asdict(cbf_config), ego_model=dataclasses.asdict(ego_model))

    avoid_rtx5080_compile_crash()
    # The warning upstream's eval.py:11 silences: int64 seeds are truncated to int32 for JAX's random keys.
    warnings.filterwarnings("ignore", ".*truncated to dtype int32.*")

    env = make_carla_env(args.task, carla_port=args.port)
    print(f"task {args.task}: steer values {env.action_config.discrete_steer}", flush=True)
    agent, extras = load_pretrained_agent(args.task, args.checkpoint, args.sha256)
    print(f"checkpoint ok: SHA-256 matches, all entries fit the agent, trained for {extras.get('step')} steps", flush=True)
    encoder, planner = DreamerEncoder(agent), DreamerPlanner(agent, action_config=env.action_config)

    args.logdir.mkdir(parents=True, exist_ok=True)
    run_config["trained_steps"] = extras.get("step")
    (args.logdir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str) + "\n")

    metrics = args.logdir / "metrics.jsonl"
    if args.safety_filter == "identity":
        n_checked = run_comparison(env, agent, encoder, planner, metrics, args.steps)
        print(f"DONE: all {n_checked} latents and actions matched upstream's. Now run:")
    else:
        print(f"CBF on: {cbf_config}", flush=True)
        totals = run_with_safety_filter(env, encoder, planner, safety_filter, metrics, args.steps)
        print(f"DONE: {totals['episodes']} episodes, {totals['steps']} steps; the CBF changed {totals['overridden_steps']} actions. Now run:")
    print(f"python dreamerv3/eval_stats.py --logdir {args.logdir}")


if __name__ == "__main__":
    run_then_exit(main)
