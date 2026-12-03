# wm_pipeline

Our Stage 1–3 code: observation + instruction (O_t, l) → encoder E → latent x_t → actor π → nominal action u_nom,
with a safety-filter slot before `env.step()` where the CBF will go later. The project brief is `../CLAUDE.md`;
the upstream code we build on is explained in `../notes/codebase_walkthrough.md`.

Nothing in this folder is upstream CarDreamer code, and upstream folders (`car_dreamer/`, `dreamerv3/`) stay untouched.

## Rules for this package

1. **Importing `wm_pipeline` must never import `carla` or `car_dreamer`.** Both need a CARLA install, and Phase A
   runs on a laptop without one. Code that talks to the real env imports them inside the function that needs them.
   `tests/test_smoke.py` enforces this by importing every module of the package in a fresh process.
2. **No edits to upstream files.** If something seems to need one, ask first.
3. **Assert shapes and dtypes at every module boundary.**
4. **Encoder and planner share one random seed per step, and take its keys in upstream's order**: keys 1–2 for
   the encoder's prior and posterior samples, key 3 for the planner's action sample. That is what makes them
   reproduce upstream's single `agent.policy` call exactly. If `encode_step` ever gains or loses a random sample,
   the planner's key skip in `act_step` must change with it; the upstream-match tests fail if they drift apart.
5. **Load checkpoints only with `load_checkpoint`, never `pickle.load`.** Upstream checkpoints are pickles, which
   can run code hidden in the file; our loader only builds arrays and optax optimizer states.

## Modules (filled in one step at a time)

| file | what it does | step | status |
|---|---|---|---|
| `observation.py` | Stage 1: `Observation` (O_t = BEV, l = route waypoints) + ground-truth state for the CBF (with every car's planned lanes and the traffic's entry since step 12) | 4a, 12 | done |
| `mock_env.py` | minimal fake of the right-turn env: same `reset`/`step` interface and obs format, plus `route_waypoints()` and `ground_truth()`; no CARLA | 4b | done |
| `actions.py` | action index / `[acc, steer]` → `(acc, steer)`, same formula as `CarlaBaseEnv.get_vehicle_control`; `Action` (u_nom / u_safe) | 4b, 6 | done |
| `dreamer_agent.py` | builds a DreamerV3 agent with the config and spaces upstream's `eval.py` uses; `load_checkpoint` loads upstream checkpoints safely (restricted unpickler) | 5, B-prep | done |
| `scripts/check_checkpoint.py` | one-off check of a real checkpoint on the CPU + "dream" figure (not part of the package: no `__init__.py`) | B-prep | done |
| `encoder.py` | Stage 2: E(O_t, l) → x_t via DreamerV3 encoder + RSSM posterior; `LatentState` (deter, stoch, logit) | 5 | done |
| `planner.py` | Stage 3: `act` (actor π → u_nom) and `imagine` (dynamics D + decoder + reward head R, open loop) | 6 | done |
| `safety_filter.py` | the slot u_safe = filter(u_nom, gt, obs); `identity_filter` (the without-CBF baseline) | 6, 12 | done |
| `cbf.py` | Stage 4: `CBFSafetyFilter`, argmin over the 15 actions of ‖u − u_nom‖² s.t. discrete-time CBF conditions for cars (`h_car`, brake/go backups) and the road corridor (`h_road`); explained in `notes/cbf_design.md` | 12 | done; a first version ran on CARLA and got stuck, this one is tested in simulation only (notes, Step 12) |
| `planned_paths.py` | where the other cars plan to drive: the Traffic Manager's plan (the BEV's orange lines) as points along CARLA's lanes | 12 | done, tested with fake waypoints; not yet run on CARLA |
| `ego_model.py` | how the ego answers commands: late and gradually, with one set of numbers per Audi; what the CBF predicts with | 12 | done, tested on the laptop |
| `cbf_calibration.py` | `fit_ego_model`: those numbers, measured from recorded episodes and judged on episodes the fit has not seen | 12 | done, tested on synthetic episodes and the lab's first data |
| `scripts/calibrate_cbf.py` | lab PC: drives pedal tests and a task's episodes without a filter and saves the fitted ego model to `logdir/cbf_model_<task>.json`; also prints when and how strongly the car answers each command, and saves the raw steps (`--from-csv` fits saved ones) | 12 | done, run on CARLA; the fit is weak for two of the three cars (notes, Step 12) |
| `runner.py` | `run_episode`: the control loop that wires the stages to `env.step()`, with per-step records | 6 | done |
| `carla_env.py` | the real CarDreamer env behind the mock's interface: `route_waypoints()` and `ground_truth()`, with `reset`/`step` passed straight through; `action_config` holds the task's own steer values | 9 | done, checked on CARLA (right turn) |
| `scripts/check_carla_env.py` | one-off check of the adapter on a running CARLA server, without any model (`--task`) | 9 | done |
| `compare_upstream.py` | Step 9's comparison: `UpstreamShadow` checks every latent and action against upstream's policy; `episode_metrics` writes the `metrics.jsonl` that upstream's `eval_stats.py` reads | 9 | done, checked on CARLA |
| `scripts/run_carla_eval.py` | runs our pipeline on CARLA with a pretrained checkpoint (`--task`: right turn hard, left turn hard, lane merge, navigation, overtake); no filter = every action checked against upstream (`run_comparison`), `--safety-filter cbf` = the CBF in the loop (`run_with_safety_filter`, no upstream check) | 9, 11, 12 | done; the CBF's first 500 steps on CARLA had no collision but got stuck, which is fixed in simulation (notes, Step 12) |
| `cbf_trace.py`, `scripts/trace_cbf.py` | record every step the CBF sees and decides, with the policy driving (shadow) or the CBF driving, so the decisions can be rerun without CARLA; also prints how often the other cars' plans were known | 12 | done, run on CARLA (its recording showed why the CBF got stuck) |
| `scripts/eval_and_push.sh` | lab PC: runs `run_carla_eval.py` on several tasks in a row (`--eval-args` passes flags through) and commits + pushes each task's results to `notes/results/<tag>/<task>/` as it finishes | 11, 12 | done, run on the lab PC with `--no-push` |
| `real_vs_imagined.py` | Step 10: `RecordingEncoder` keeps an episode's BEVs and latents; `compare_with_imagination` imagines H steps from one of them under the executed actions and lines the result up with the real BEVs | 10 | done, checked on CARLA |
| `figures.py` | `write_png` (standard library only) and the labeled real-vs-imagined figure (matplotlib), saved under 500 KB for GitHub | 10 | done |
| `scripts/real_vs_imagined.py` | drives one CARLA episode and saves the real-vs-imagined figure, with per-step pixel errors | 10 | done |

## Setup (in WSL, once per machine)

```bash
sudo apt install -y python3.10-venv        # Ubuntu's Python ships without venv/pip
cd ~/projects/CarDreamer
python3 -m venv .venv                       # .venv is already ignored by upstream's .gitignore
.venv/bin/pip install -r wm_pipeline/requirements-phase-a.txt
```

Every version in `requirements-phase-a.txt` is upstream's own pin (`pyproject.toml`, `dreamerv3/requirements.txt`),
with the CPU builds of jaxlib and TensorFlow. TensorFlow does no math here: it is only needed because importing
DreamerV3's `embodied` package imports it. The venv is about 1.7 GB.

## Run the tests

```bash
cd ~/projects/CarDreamer && .venv/bin/pytest wm_pipeline -v
```

About 20 s on the laptop; most of it is building one random `xsmall` DreamerV3 agent (shared by all tests through
`tests/conftest.py`) and compiling the encoder and planner functions once.

`tests/__init__.py` is intentionally empty: it makes pytest put the repo root on `sys.path`, so `import wm_pipeline`
works when you run plain `pytest` from the repo root.
