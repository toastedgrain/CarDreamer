# notes/

Our own notes for the World Model + CBF project (AICPS lab, UC Irvine).
Nothing in this folder is upstream CarDreamer code; the project brief is in `../CLAUDE.md`.

| File | What it covers | Written in step |
|---|---|---|
| `README.md` | this index + the step log below | 1 |
| `codebase_walkthrough.md` | one `step()` of `carla_right_turn_hard`: config → env → observer → BEV → reward → termination | 2 |
| `stages_1_3.md` | each stage 1–3 module: inputs/outputs/shapes, and how it maps to (O_t, l), E, D, R, π, C, u_nom; measured shapes and parameter counts; open questions for the mentor | 7 |
| `figures/right_turn_hard_dream.png` | the trained world model "dreaming" 3 s of the right turn while its actor drives (every 3rd imagined frame) | Phase B prep |
| `cbf_design.md` | Stage 4, the CBF safety filter: the safe set {cars, road boundaries}, `h_car` and `h_road`, the discrete-time CBF condition, the 15-action argmin, the calibration step, and where each piece comes from in the three papers | 12 |

## Repo layout and git
- The clone lives in WSL at `~/projects/CarDreamer` (Linux filesystem: fast for Python, and OneDrive never touches `.git`).
- `master` = upstream CarDreamer, never committed to. All our work goes on `dev`.
- Remotes: `origin` = our fork (`toastedgrain/CarDreamer`), `upstream` = `ucd-dare/CarDreamer`.
  Pulling upstream fixes later: `git fetch upstream && git merge upstream/master` (on `dev`).

## Step log

### Step 1: repo setup (2026-10-21)
- Cloned `ucd-dare/CarDreamer` at upstream commit `1601324`, created the `dev` branch, added `notes/` and the project `CLAUDE.md`.
- Verify: `git branch` shows `* dev`; `git log --oneline -2` shows our commit on top of `1601324`.

### Step 2: code walkthrough (2026-10-21)
- Wrote `codebase_walkthrough.md`: one `step()` of `carla_right_turn_hard` traced through config → env → observer → BEV → reward → termination, with `file:line` references, plus a preview of where the DreamerV3 agent plugs in.
- Corrected facts in `../CLAUDE.md` that the code contradicted: right-turn steer set, BEV layers, waypoint format, collision lag, TTC meaning, and eval sampling.
- Verify: spot-check a few `file:line` references in the note; its last section has commands that run without CARLA.

### Step 3: package skeleton (2026-10-21)
- Created `wm_pipeline/`, our own package, separate from upstream. It has a README with the package rules and the planned modules for Steps 4–6, and `tests/test_smoke.py`, which checks that importing `wm_pipeline` never imports `carla` or `car_dreamer` (Phase A has no CARLA).
- Phase A Python environment: `.venv` in the repo root (already ignored by upstream's `.gitignore`), with Python 3.10.12, numpy 1.24.3 (upstream's pin) and pytest 9.1.1. Setup commands are in `wm_pipeline/README.md`.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 1 passed, and `git diff master --stat` lists only `notes/`, `wm_pipeline/` and `CLAUDE.md`.

### Step 4a: Stage 1 data structures (2026-10-21)
- `wm_pipeline/observation.py` defines what Stage 1 hands to the rest of the pipeline:
  - `Observation`: O_t = `bev` (128, 128, 3) uint8, plus l = `instruction`.
  - `RouteInstruction`: `waypoints` (N, 3) float64 rows of (x, y, yaw°), with N ≤ 60.
  - `VehicleState`: one car's position, yaw, velocity and 4-corner polygon.
  - `GroundTruthState`: `timestep`, `ego`, and `others` (never including the ego).
- `make_observation(raw_obs, route_waypoints)` keeps only the BEV (decision: BEV only, no camera) and the route.
- Every class checks its shapes and dtypes when it's created. Ground truth stays separate from `Observation`, so the world model never sees it.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 13 passed.

### Step 4b: minimal mock env + action decoding (2026-10-21)
- `wm_pipeline/actions.py`: `decode_action` turns an action into the `(acc, steer)` command with the same formula as `CarlaBaseEnv.get_vehicle_control`. The defaults are the right-turn values: index 0–14 → acc ∈ {−2, 0, 2} × steer ∈ {−0.9, −0.3, 0, 0.3, 0.9}. Continuous `[acc, steer]` is clipped to [−3, 3] × [−1, 1], where upstream clipping happens in DreamerV3's wrapper / CARLA.
- `wm_pipeline/mock_env.py`: `MockCarDreamerEnv` has the same `reset()` / `step()` 4-tuple and the same obs keys, shapes and dtypes as the real right-turn env, plus `route_waypoints()` and `ground_truth()`. It's deliberately minimal:
  - random-noise images;
  - the ego slides along a straight 48 m route at 4 m/s, whatever the action is;
  - 3 cross-traffic cars move at constant velocity;
  - nothing collides, and the reward is always 0;
  - the episode ends after `episode_length` steps;
  - it's seeded, so the same seed gives the same episode;
  - stepping before `reset()` or after the episode is over raises an error.
- The smoke test now imports every module in the package, so any module with a top-level `import carla` fails it.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 40 passed.

### Step 5: Stage 2 encoder (2026-10-21)
- New packages, all at upstream's pins and installed from `wm_pipeline/requirements-phase-a.txt`: jax/jaxlib 0.4.34 (CPU), optax, tensorflow-probability, tensorflow-cpu 2.13, ruamel.yaml, cloudpickle.
  TensorFlow is only there because importing DreamerV3's `embodied` package imports it.
- `wm_pipeline/dreamer_agent.py`: `make_config(size, overrides)` and `build_agent(config)` build a DreamerV3 agent the way `dreamerv3/eval.py` does, with the same observation and action spaces as the right-turn task.
- `wm_pipeline/encoder.py`:
  - `LatentState` is x_t, made of `deter` (GRU memory: 512 for small, 64 for xsmall), `stoch` (32 × 32, each row a one-hot sample) and `logit` (32 × 32, the distribution `stoch` was sampled from). `features()` gives deter + flattened stoch, which is what the heads read.
  - `DreamerEncoder.encode(obs, prev, prev_action)` runs upstream's own `preprocess` → CNN encoder → `rssm.obs_step` on the agent's weights, using upstream's `nj.pure` + `nj.jit` mechanism. `prev=None` means the first step of an episode.
- Key test: over two steps, with the same weights, BEV and random keys, `encode()` gives **bit-for-bit the same latent** as upstream's `agent.policy(..., mode="eval")`. I also confirmed the check fails when the random keys differ.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 47 passed in about 20 s.

### Step 6: Stage 3 planner, safety-filter slot and runner (2026-10-21)
- `Action` (in `actions.py`) is one command: `index`, `acc`, `steer`; `one_hot`, the agent's format, which is fed back to the encoder; and `env_action`, what `env.step()` takes. It covers continuous mode too, for the later CBF.
- `planner.py`, `DreamerPlanner`:
  - `act(x_t, seed)` samples u_nom from upstream's actor, exactly as eval mode does.
  - `imagine(x_t, actions, seed)` rolls the RSSM forward under given actions with no observations and decodes `bev` (H, 128, 128, 3) uint8 and `reward` (H,). It's the recipe of upstream's `WorldModel.report()` open-loop videos.
- Random keys: upstream's single policy call uses keys from one per-step seed in this order: prior sample, posterior sample, action sample. Our encoder and planner share the step seed, and the planner skips the encoder's two keys.
- `safety_filter.py`: `identity_filter(u_nom, gt) -> u_nom`, the slot the CBF will replace.
- `runner.py`: `run_episode(env, encoder, planner, safety_filter, seed, max_steps)` runs Stage 1 → 2 → 3 → filter → `env.step`. It feeds **u_safe**, the action actually executed, back to the encoder, and returns an `EpisodeLog` of `StepRecord`s (gt, u_nom, u_safe, reward, done, terminal flags).
- Key tests:
  - encoder + planner pick **exactly** upstream's eval action (and fail if the key skip is removed);
  - over a whole mock episode the runner chooses exactly what upstream's `agent.policy` loop chooses;
  - one imagined step gives exactly the encoder's next `deter`;
  - an "always brake" filter changes both what the env executes and what the world model is told.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 68 passed in about 20 s.

### Step 7: Stages 1–3 write-up (2026-10-21)
- Wrote `stages_1_3.md`. It contains:
  - the symbol map (O_t, l, gt, E, x_t, D, R, π, C, u_nom, u_safe, with what's used while driving);
  - one section per module;
  - a measured shapes and parameter-count sheet for `xsmall` and `small`;
  - the annotated control step;
  - what's verified and what isn't;
  - open questions for the mentor.
- Measured: `small` with the 128×128 BEV has 30.5M trainable parameters, not ~18M. 17.9M is the same preset at 64×64. Corrected in `../CLAUDE.md`.
- Phase A (Steps 1–7) is complete. Next is Phase B on the GPU machine.

### Phase B prep: the pretrained checkpoint on the laptop (2026-10-21)
- Downloaded `CarDreamer_checkpoints/right_turn_hard.ckpt` (371.0 MB) from `huggingface.co/ucd-dare/CarDreamer` to WSL `~/checkpoints/cardreamer/`, outside the repo. Its SHA-256 matches the published `1338b236…3351bbd`.
- Upstream checkpoints are **pickles**, and plain `pickle.load` can run code hidden in the file. `load_checkpoint` (in `dreamer_agent.py`) uses a restricted unpickler that only builds numpy arrays and optax optimizer-state NamedTuples. A safe inspection showed the file contains exactly those: `step` = 461,400, `replay` = None, and 100 arrays + 3 optimizer states.
- The checkpoint was trained in **float16**: upstream's float16 optimizer adds loss-scaling state. So the agent must be built with `jax.precision: float16`. Built that way, all 103 entries fit our 128×128 `small` agent exactly (30.5M trainable).
- `wm_pipeline/scripts/check_checkpoint.py` reruns every check and saves `figures/right_turn_hard_dream.png`:
  - the trained actor accelerates at the episode start;
  - in a 3 s dream, the model imagines the road, the ego car, the route turning right at an intersection, and cross traffic.
- Verify: `.venv/bin/pytest wm_pipeline -v` gives 74 passed (6 new loader tests, no download needed). With the checkpoint downloaded: `PYTHONPATH=. .venv/bin/python wm_pipeline/scripts/check_checkpoint.py --checkpoint ~/checkpoints/cardreamer/right_turn_hard.ckpt --out /tmp/dream.png`.

### Step 8: upstream eval of the pretrained checkpoint on the lab machine (2026-11-03)
- Ran upstream's `dreamerv3/eval.py` on `carla_right_turn_hard` with `right_turn_hard.ckpt`, on the lab PC (RTX 5080, 16 GB). The full setup and commands are in `../CLAUDE.md` section 4.
- Result over 289 episodes (50,000 steps, about 15 minutes):

  | Metric | Ours | Paper |
  |---|---|---|
  | Success | 100.00% | 99.58% |
  | Collision | 0.00% | 0.42% |
  | Avg speed (m/s) | 2.95 ± 0.02 | 2.92 |

  Also: out of lane 0%, time exceeded 0, avg episode length 171.3 steps, avg score 345.93.
- How to read it:
  - The results are consistent with the paper, but not better than it. If the true failure rate were the paper's 0.42%, there would still be about a 30% chance of 0 failures in 289 episodes. Zero failures only tells us the true rate is probably below about 1%.
  - The `±` from `eval_stats.py` is the standard error over 3 batches of episodes, so `0.00% ± 0.00%` means no batch had a failure, not that there's no uncertainty.
  - "Avg. Speed Over 4 Ratio" (73.75%) is mean speed ÷ 4 m/s (`eval_stats.py:65`), not the share of time spent above 4 m/s.
- Differences from upstream's setup: Triton matmul off (`--xla_gpu_enable_triton_gemm=false`, needed to avoid a compile crash), CARLA's Windows build with Python in WSL2, TensorFlow CPU build. No side-by-side run on upstream's exact setup was done, so their effect isn't measured.
- The metrics are on the lab machine in `logdir/eval_right_turn_hard/metrics.jsonl` (gitignored).
- Verify, on the lab machine from the repo root: `python dreamerv3/eval_stats.py --logdir ./logdir/eval_right_turn_hard`.
- Not done yet: Step 9 (our runner with the same checkpoint) and Step 10 (real vs imagined BEV).

### Step 9: our runner on CARLA, compared with upstream's eval (2026-11-05)
- `wm_pipeline/scripts/run_carla_eval.py` drove 50,000 steps of `carla_right_turn_hard` with our stages 1–3: the CARLA adapter, `Observation`, `DreamerEncoder`, `DreamerPlanner`, the identity safety filter, then `env.step`. It used `right_turn_hard.ckpt`, float16, on the lab machine's GPU.
- **Check 1, the same action at every step:** upstream's `agent.policy` ran alongside on the same frames with the same seeds. Every latent (deter, stoch, logit) was bit-identical and every action identical. The script stops at the first difference, and it reached its 50,000-step target, so no step differed. A 646-step test run before it also matched at every step.
- **Check 2, the same results:** both runs are scored by upstream's own `eval_stats.py`.

  | Metric | Upstream eval (Step 8) | Our pipeline | Paper |
  |---|---|---|---|
  | Episodes | 289 | 296 | — |
  | Success | 100.00% ± 0.00% | 99.66% ± 0.34% | 99.58% |
  | Collision | 0.00% ± 0.00% | 0.34% ± 0.34% (1 episode) | 0.42% |
  | Out of lane | 0.00% | 0.00% | — |
  | Avg speed (m/s) | 2.95 ± 0.02 | 2.98 ± 0.02 | 2.92 |
  | Avg episode length (steps) | 171.30 ± 1.83 | 169.16 ± 1.72 | — |
  | Avg score | 345.93 ± 0.11 | 343.52 ± 1.76 | — |
- How to read it:
  - **The one collision doesn't come from our wrapper.** Check 1 shows our pipeline chose exactly what upstream's policy chooses from the same frame. The two runs saw different traffic: the gap between cross-traffic cars is random (`np.random.uniform` in `carla_wpt_fixed_env.py`), and so is CARLA's traffic manager.
  - **1 collision in 296 episodes is consistent with 0 in 289.** If both runs had the same true rate, a split like this would be common. It is also close to the paper's 0.42%. The lower average score comes mostly from that episode: the collision penalty, and no destination bonus.
  - **Speed and episode length differ by about one standard error**, which is normal run-to-run variation. The `±` is the standard error over 3 batches of episodes (see Step 8).
- The metrics are on the lab machine in `logdir/runner_right_turn_hard/metrics.jsonl` (gitignored).
- Verify, on the lab machine from the repo root:
  - `PYTHONPATH=. python wm_pipeline/scripts/run_carla_eval.py --logdir <new dir>` should end with `DONE: all ... matched`.
  - `python dreamerv3/eval_stats.py --logdir <that dir>` gives the table.
  - On the laptop, `.venv/bin/pytest wm_pipeline -q` gives 92 passed.
- Next: Step 10, real vs imagined BEV.

### Step 10: real vs imagined BEV on CARLA (2026-11-05)
- `wm_pipeline/scripts/real_vs_imagined.py` drove one episode of `carla_right_turn_hard` with our pipeline and the pretrained checkpoint: 168 steps, destination reached. From steps 20 (approaching the junction), 60 (turning) and 100 (after the turn, in the cross-traffic lane), the world model imagined 3 s ahead. It started from the latent x_t and was given only the actions the car actually took, with no frames after the start.

  ![Real vs imagined BEV](figures/real_vs_imagined_right_turn_hard.png)

- Mean pixel difference from the real BEV (0–255, lower is better). "No-move" is the error of guessing that nothing changes after the start frame.

  | Start step | | +0.6 s | +1.2 s | +1.8 s | +2.4 s | +3.0 s |
  |---|---|---|---|---|---|---|
  | 20 (approach) | model | 3.6 | 5.4 | 7.8 | 11.6 | 12.6 |
  | | no-move | 8.7 | 20.6 | 20.5 | 26.4 | 30.0 |
  | 60 (turning) | model | 5.1 | 6.4 | 7.4 | 9.1 | 9.5 |
  | | no-move | 25.0 | 32.9 | 35.3 | 36.8 | 35.3 |
  | 100 (after the turn) | model | 7.1 | 10.2 | 10.8 | 13.9 | 13.7 |
  | | no-move | 33.0 | 37.4 | 39.7 | 43.3 | 43.8 |

- How to read it:
  - **The model beats the no-move guess at every start and every horizon** (at 3.0 s: 12.6 vs 30.0, 9.5 vs 35.3, 13.7 vs 43.8). So it predicts how the scene moves; it isn't just repeating the last frame.
  - **Its error grows with the horizon**, as expected when imagining with no new frames.
  - **What it gets right:** the road layout turning with the ego, the route, the cross-traffic lane and the other cars' planned paths.
  - **What it gets wrong:** the exact positions and timing of other cars, clearest in the step 20 rows. The flow spawns cars at random gaps, so cars that appear after the start frame are probably partly unpredictable from the BEV.
  - **The error is averaged over the whole image,** most of which is static road. So compare the model against no-move, not against 0.
  - **This is one episode with three start points:** a sanity check, not a measurement. An earlier run the same day showed the same picture: the model below no-move everywhere, with one brief spike (21.8 at +2.4 s from step 20).
- Verify, on the lab machine from the repo root: `PYTHONPATH=. python wm_pipeline/scripts/real_vs_imagined.py --out <file>.png`. A new episode gives different numbers. On the laptop, `.venv/bin/pytest wm_pipeline -q` gives 100 passed.
- Phase B Steps 8–10 are done.

### Step 11: our pipeline on left turn hard, lane merge and navigation (2026-11-11)
- **What ran:** on the lab machine, `wm_pipeline/scripts/eval_and_push.sh --no-push` ran `run_carla_eval.py --task <task>` for each task in turn: 50,000 steps per task, each with its own pretrained checkpoint from Hugging Face (SHA-256 checked), float16 on the GPU, and the identity safety filter. It's the same run as Step 9, on three more tasks. These three steer with `common.yaml`'s ±0.6/±0.2 rather than right turn's ±0.9/±0.3, and the env adapter now reads each task's own values (commit 638ded5).
- **Check 1, the same action at every step:** all 150,457 latents and actions matched upstream's `agent.policy` (50,080 on left turn, 50,171 on lane merge, 50,206 on navigation). Upstream's own `eval.py` would have driven exactly the same way from these frames, so everything below describes the checkpoints and the simulator, not our wrapper.
- **Compared with the paper,** scored by upstream's `eval_stats.py`. Right turn hard from Step 9 is included for reference.

  | Task | Checkpoint trained for (steps) | Episodes | Success: ours / paper | Collision: ours / paper | Avg speed (m/s): ours / paper |
  |---|---|---|---|---|---|
  | Left turn hard | 3,413,200 | 239 | 95.78% ± 0.42% / 92.36% | 4.22% ± 0.42% / 7.64% | 2.98 / 2.97 |
  | Lane merge | 189,100 | 269 | 98.50% ± 0.75% / 90.61% | 1.50% ± 0.75% / 9.39% | 5.21 / 5.17 |
  | Navigation | 417,200 | 114 | 66.67% ± 5.34% / 80.95% | 4.39% ± 3.16% / 7.58% | 3.98 / 3.97 |
  | *Right turn hard (Step 9)* | *461,400* | *296* | *99.66% / 99.58%* | *0.34% / 0.42%* | *2.98 / 2.92* |

- **How the episodes ended, and other metrics:**

  | Metric | Left turn hard | Lane merge | Navigation |
  |---|---|---|---|
  | Out of lane | 0.00% | 0.00% | 11.40% ± 4.39% |
  | Time limit reached (500 steps) | 0% | 0% | 18% ± 6% |
  | Avg travel distance (m) | 60.82 | 96.56 | 176.68 |
  | Avg episode length (steps) | 209.38 | 186.58 | 440.40 |
  | Avg score | 401.97 | 686.75 | 1058.13 |
  | Speed Over 4 Ratio | 74.46% | 130.23% | 99.47% |

- **What the metrics mean:**
  - Every episode ends in exactly one way: destination reached (= success), collision, out of lane, or the time limit. So the rates add up to about 100%. For navigation that's 66.7 + 4.4 + 11.4 + 18 ≈ 100; the small excess comes from rounding and `eval_stats.py` averaging 3 batches.
  - **Speed Over 4 Ratio** is the speed divided by 4 m/s for every task, a fixed yardstick. Lane merge's target speed is 6 m/s (`tasks.yaml`), so 130% is expected, not an error.
  - **Score** is the summed reward. It can't be compared across tasks, which have different route lengths and reward settings.
- **The gaps from the paper are real, not luck,** at least for lane merge and navigation. The `±` is a standard error over just 3 batches, which understates the uncertainty. 95% ranges from the episode counts (Wilson intervals; the counts are rate × episodes, so approximate):
  - Lane merge collisions: about 4 of 269, so 0.6–3.8%. The paper's 9.39% is far outside. Success: 96.2–99.4%, against the paper's 90.61%.
  - Navigation success: about 76 of 114, so 57.6–74.7%. The paper's 80.95% is outside.
  - Navigation collisions: about 5 of 114, so 1.9–9.9%. The paper's 7.58% is **inside**, so navigation's collisions agree with the paper, and its gap is timeouts and leaving the lane.
  - Left turn is borderline: success 92.5–97.7% and collisions 2.3–7.5%, with the paper's 92.36% and 7.64% just outside.
- **What the differences are not:**
  - **Not our pipeline:** Check 1.
  - **Not a different driving style:** average speeds match the paper within 0.04 m/s on all four tasks. The differences are in the rare events: crashes, timeouts and leaving the lane.
  - **Not training length:** lane merge's checkpoint trained for only 189,100 steps, inside the 150k–200k steps in which the paper says its tasks converge, and it beat the paper by the most. Left turn's trained for 3.4M steps and beat it a little. Navigation's trained for 417k steps and fell short. There's no pattern.
- **Possible causes (none tested):**
  - **The CARLA build.** We run CARLA 0.9.15's Windows build; the paper used Linux. Small differences in the traffic manager's driving (how other cars accelerate, change lanes or cut in) would change how often a merge or a turn goes wrong.
  - **The paper's evaluation.** The published checkpoints may not be the exact models behind the paper's table, or its evaluation used settings the paper doesn't report (traffic, number of episodes, seeds).
  - **Navigation's timeouts are on a knife edge.** Success means covering 200 m of route (`SUCCESS_DISTANCE_THRESHOLD` in `carla_navigation_env.py`) within the 500-step limit (`time_limit` in `tasks.yaml`), an average of 4 m/s. Our car averaged 3.98 m/s, at which 200 m takes about 503 steps. Any slowdown for traffic tips an episode into a timeout, so a small change in traffic moves many episodes from success to timeout or back. Navigation is also the most random task (random start, random route, 50 autopilot cars) and had the fewest episodes (114).
  - Telling these apart would need the same checkpoints run on a Linux CARLA machine.
- **Summary for the meeting:**
  1. Our pipeline reproduces upstream's policy exactly on all four tasks (200,000+ steps checked in total).
  2. The driving matches the paper: the speeds agree on every task.
  3. Success differs from the paper by task, in both directions, and training length doesn't explain it. The evaluation setup (CARLA build, or the paper's exact protocol) is the likely cause. That's an open question, not a bug.
- **Where the results are:** `notes/results/2026-11-11/<task>/` (`eval_stats.txt`, `metrics.jsonl`, `run_tail.txt`), pushed from the lab machine on 2026-12-02. Full logs are in `logdir/runner_2026-11-11_<task>.log` (gitignored).
- **Verify,** on the lab machine from the repo root: `bash wm_pipeline/scripts/eval_and_push.sh --no-push --tag <new tag>`, then `cat notes/results/<tag>/*/eval_stats.txt`. New traffic gives slightly different numbers. On the laptop, `.venv/bin/pytest wm_pipeline -q` gives 104 passed.

### Step 12: the CBF safety filter, and overtake support (2026-11-19; overtake ran on CARLA on 2026-12-02; the CBF's first version got stuck there, the new one of 2026-12-03 had 0 collisions in 186 episodes there but 16 timeouts)
- **Goal:** 0 collisions on `carla_left_turn_hard` (4.22% with the policy alone, Step 11), using the mentor's safe set {cars, road boundaries}. Also run the pipeline on `carla_overtake` as a test of a new task.
- **What was built** (design and the papers behind each choice: `cbf_design.md`):
  - `wm_pipeline/cbf.py`: `CBFSafetyFilter`. At every step it picks u_safe = argmin over the 15 discrete actions of ‖u − u_nom‖², subject to the discrete-time CBF condition h(x_{k+1}) ≥ (1 − γ) h(x_k) for two barriers:
    - `h_car`: the clearance to every other car over the next 3 s, under the better of two backups (brake to a stop, or keep accelerating along the route), minus a 0.5 m margin. Other cars are predicted at constant velocity. (Changed on 2026-12-02, see the end of this step.)
    - `h_road`: 2.5 m minus the distance from the route of the point the ego reaches in 0.5 s.
    - If nothing passes both, the road condition is dropped; if nothing passes the car condition, the action with the largest `h_car` is taken. Each case is counted per episode (`cbf/*` keys in `metrics.jsonl`).
  - The filter reads the simulator's ground truth (every car's position, velocity, heading and outline) and the route. The world model never sees it. The runner gives the world model the executed action (`a_prev = u_safe`).
  - `wm_pipeline/cbf_calibration.py` + `scripts/calibrate_cbf.py`: measure how CARLA's car responds to each acc command and to steering (CarDreamer's commands are pedal and steering positions, not accelerations), and save them as `logdir/cbf_model_<task>.json`. The CBF needs this file.
  - `run_carla_eval.py --safety-filter cbf`, with a `--cbf-<setting>` flag per tunable number. It writes `run_config.json` with every setting used. `eval_and_push.sh --eval-args "..."` passes the flags through.
  - `carla_overtake` added to `PRETRAINED_CHECKPOINTS` (SHA-256 from Hugging Face). Overtake has no camera observation; nothing in our code reads the camera.
  - `run_then_exit` (`carla_env.py`) now ends every script that creates a CarDreamer env, so none of them hangs on the monitor thread.
- **Tested on the laptop** (`wm_pipeline/tests/test_cbf.py`, with the filter's own models standing in for CARLA). Each scenario crashes without the filter and doesn't with it:
  - a stopped car ahead while the policy keeps accelerating: the ego stops behind it, only the acc command changed;
  - a car crossing the route: the ego waits, then goes;
  - the ego's front already in a crossing lane while the policy brakes: the CBF overrules the brake and drives clear;
  - the policy steering off the road: 8.8 m from the route without the filter, at most 2.35 m with it (corridor 2.5 m);
  - plus: all 15 actions pass unchanged when nothing is near, the calibration recovers known dynamics, and the summary resets per episode.
- **Not tested yet:** anything on CARLA. The open questions are how well "other cars keep their velocity" holds at the junction, and whether waiting for gaps turns collisions into timeouts. Also, with the CBF on there is no upstream check, since a changed action takes the car where upstream's policy never drove.
- **Overtake on CARLA without the CBF (2026-12-02, tag `overtake2`): matches the paper.** 50,000 steps, checkpoint trained for 790,000 steps, identity filter.
  - All 50,170 latents and actions matched upstream's `agent.policy`.

  | | Episodes | Success | Collision | Out of lane | Time limit | Avg speed (m/s) |
  |---|---|---|---|---|---|---|
  | Ours | 156 | 100% | 0% | 0% | 0% | 3.13 |
  | Paper | not reported | 100% | 0% | not compared | not compared | 3.12 |

  - 0 collisions in 156 episodes still allows a true rate of up to 1.9% (95%). There is nothing for the CBF to improve here; left turn (10 collisions in 239 episodes, Step 11) is the test for it.
  - Results: `notes/results/overtake2/carla_overtake/`. The 500-step smoke run's `eval_stats.txt` (`overtake_smoke2`) shows `nan` because `eval_stats.py` averages 3 equal batches and that run had 2 episodes.
- **First lab run of the calibration (2026-12-02): the fit failed.** All 10 episodes drove (9 reached the destination, 1 collided), then the fit stopped: cautious braking −0.59 m/s², cautious accelerating −0.75 m/s² (accelerating should be positive).
  - **What it means:** in over a fifth of the steps with the accelerate command, the car was slowing down. The fit assumes a command takes full effect within the same 0.1 s step, and on CARLA that isn't so.
  - **Suspected cause, not confirmed:** the car answers late (or ramps up), while the policy switches pedals often, so a step's speed change belongs to an earlier command. In a simulation, a one-step delay makes the fit fail with wrong signs, and an instant response doesn't.
  - **Why the laptop tests missed it:** their synthetic car answers instantly, the same assumption the fit makes.
  - **What it affects:** the CBF's own one-step prediction makes this assumption too, so the filter may need to change, not only the fit. No CBF run on CARLA until this is settled.
  - **Next:** `calibrate_cbf.py` now first drives two pedal tests (fixed commands, no policy), prints the response by delay and by how long a command is held, and saves every step to `logdir/cbf_calibration_<task>_<time>.csv` before fitting.
- **What the lab data showed (2026-12-02, 12 recorded episodes):**
  - **The car answers late and gradually.** A pedal or steer command acts about one step (0.1 s) later and then builds up over a few steps. So "one command = one acceleration" was wrong, both in the fit and in the CBF's prediction.
  - **The ego is a random Audi every episode** (`world_manager.py:145`). The 12 episodes fall into three groups with clearly different launches and brakes. That these groups are the three Audi models is likely but not confirmed: the file did not record the car's size. It does now.
  - Predicting the speed 1 s ahead on unseen episodes is off by 0.64 m/s with the old model and 0.30 m/s with one late-and-gradual model per group. The heading after 0.5 s: 4.0 degrees off with the old model, 1.9 with the new form (0.9 in the final fit, which skips the first second after a spawn).
- **The fix (2026-12-02):**
  - New `wm_pipeline/ego_model.py`: acceleration = carry x last acceleration + now[command] + before[last command] + drag x speed, one set of numbers per car (recognized by its length); steering has the same form. The CBF uses it to predict every candidate action and both backups, and remembers the last step (speed, heading, command) to do so.
  - `cbf_calibration.py` fits it, and judges every fit on episodes it has not seen. `calibrate_cbf.py` drives pedal tests until every Audi had 5 (the policy only taps the brake, so nothing else shows what a held brake does), then the policy episodes. `--from-csv` refits saved driving without CARLA.
- **Four more weak points, found by simulating the left turn with the measured cars** (a rough simulation, traffic made up):
  - The car's outline was drawn pointing at the next route point, less than 1 m away: 22 degrees off at half of all steps, up to 90. This was the cause of most simulated crashes. The predicted path now starts where the car really points and curves onto the route (`RoutePath`).
  - Traffic that starts from standstill speeds up, and constant velocity missed that: a car that is speeding up or slowing down is now also predicted at its own acceleration.
  - 3 s was too short to see a car 4 s away: the horizon is 5 s.
  - When nothing was safe, the filter switched between brake and throttle every step. It now drives the better backup until something is safe again.
  - Tried and removed: also requiring the go backup to work 0.3 s late. It did not help.
- **Simulation results** (measured cars with pedals 80-120% as strong as the model says, noise on top; two made-up drivers; traffic gaps of 6 s on average, 60 drives each):

  | Driver | No filter | Old filter | New filter |
  |---|---|---|---|
  | looks for gaps | 58 arrived, 2 crashed | 60 arrived | 60 arrived |
  | ignores traffic | 43 arrived, 17 crashed | 56 arrived, 4 crashed | 60 arrived |

  With 3 s gaps, driver ignoring traffic: 40 of 40 arrived. With traffic too dense to cross: the new filter never crashed, and waited until the time limit. This says the logic is sound; it does not predict CARLA's numbers.
- **Second calibration on CARLA (2026-12-02): it worked.** The three cars are confirmed (3.71, 4.18 and 4.86 m long), 18 pedal tests and 10 policy episodes (all 10 reached the destination). The car strays at most 0.61 m from its route without a filter, far inside the 2.5 m corridor.
  - Held-out speed error after 1 s: 0.29 m/s (3.71 m car), 0.87 (4.18 m), 0.88 (4.86 m). Heading error after 0.5 s: 1.4 degrees.
  - **The fit is weak for two of the three cars,** and slightly unsafe for the first: in pedal test 1 the 3.71 m car needed 2.29 m to stop from 4.48 m/s, and the model without caution says 1.97 m. All three cars brake hard just before they stand still, which one constant brake strength can't describe.
- **First CBF run on CARLA (2026-12-02, 500 steps, 1 episode): no collision, but it got stuck.** Time limit after 30 of about 62 m. Nothing passed the car condition at 337 of 501 steps, 314 actions were changed, and h_car fell to -2.59 m. No full run until this is understood.
  - A rough simulation with the calibrated cars and traffic as dense as `tasks.yaml` asks for (6-8 m between spawns) also waits forever. That doesn't prove the cause: the summary has no step-by-step record.
  - `scripts/trace_cbf.py` (new) records every step: the policy driving with the CBF only watching (shadow), then the CBF driving. Its file is enough to rerun the decisions on the laptop.
- **Why it got stuck (2026-12-03, from the recording: 12 policy episodes and 4 CBF episodes, of which 2 timed out; 0 collisions):** the CBF predicted every other car in a straight line, but on this task a third of them turn left and a third turn right. Standing at the crossing looked unsafe at 533 of the 646 steps the ego stood there. A car really came closer than the 0.5 m margin at 8 of them.
- **The fix (2026-12-03):**
  - **The other cars follow their planned lanes** (new `planned_paths.py`). The plans come from CARLA's Traffic Manager. CarDreamer already draws them into the BEV, so the CBF knows nothing the policy doesn't see. Their speed isn't known, so they may slow down or speed up by 2 m/s^2, to at most 9 m/s.
  - **Don't stop in a crossing.** With the plans alone, the ego stopped in the middle of the crossing while it was empty, and was then hit by a car that came later (14 of 75 simulated drives). Braking now only counts as safe if the ego then stands clear of every crossing lane, even an empty one.
  - **Once in, drive out.** If the policy brakes in the middle of the crossing, the CBF drives on, because stopping there is what got it hit.
  - **In an emergency the road still counts.** When nothing was safe for the cars, the old code ignored the road rule, although its comment said otherwise. Found in a simulated drive that left the lane.
  - **Optional, off by default:** `--cbf-expect-new-cars 1` also assumes a new car may appear at the traffic's spawn point at any moment CarDreamer allows it.
  - Tried and removed: rating "stand in the crossing" as less bad than "drive on close to a car" when nothing is safe. It made the ego stop in the crossing: 6 crashes in 90 drives instead of 0.
- **Simulation results (2026-12-03).** The traffic is replayed from the recording (cars come as densely as in the task). The ego is the calibrated model, with pedals 80-120% as strong and noise. Drivers: steady at 4 or 6 m/s, and "nervous" ones that coast or brake at random, like the real policy does while it's held.

  | Filter | Drives | Arrived | Crashed | Ran out of time |
  |---|---|---|---|---|
  | none (4 m/s drivers) | 100 | 34 | 66 | 0 |
  | the CBF that got stuck on CARLA | 80 | 20 | 5 | 55 |
  | **new CBF (default)** | 220 | 207 (94%) | **0** | 13 (6%) |
  | new CBF, `--cbf-expect-new-cars 1` | 140 | 118 (84%) | **0** | 22 (16%) |
  | new CBF, `--cbf-margin 0.3` | 220 | 215 (98%) | **0** | 5 (2%) |

  - With things made worse on purpose (plans that arrive 3 or 6 m late, plans 0.3 m off, pedals only 70-80% as strong, twice the noise), 30 drives each: default 3 crashes in 210, with `expect_new_cars` 0 in 120. Plans that arrive late cost time: 17 of 30 drives ran out of time when they came 6 m late.
  - What this doesn't show: the simulated drivers aren't the real policy, and they always drive up to the crossing in a similar way. It says the logic works, not what the numbers on CARLA will be. 0 crashes in 220 still allows a true rate of up to 1.4% (95%).
  - The default keeps the 0.5 m margin, although 0.3 m waits less, because CARLA's cars will differ from the model more than the simulation's do.
- **Known limits:** if the way out of a crossing is blocked by a stopped car, the filter may still prefer driving on (the left turn's exit has no other traffic). The filter takes about 16 ms per step on the laptop.
- **Short test of the new CBF on CARLA (2026-12-03, `trace_cbf.py`, 16 episodes):** the other cars' plans were known 95% of the time (12,269 of 12,895).
  - The CBF drove 4 episodes: 0 collisions, 3 arrived, 1 ran out of time.
  - Closest pass to another car (gap between the outlines): 0.76 to 1.41 m with the CBF (4 episodes). With the policy alone, 0.15 m or less in 9 of 12 episodes, 0.58 to 0.83 m in the other 3. No episode had a collision.
  - The episode that ran out of time had 15 cars in a row crossing the ego's way. Judged by where the cars really went, the first gap of 0.3 m or more for driving straight through from its waiting place came at step 438. Finishing takes at least 79 more steps, and the limit is 500. Starting from up to 8 m further back would have helped little. The CBF set off about 17 steps after that gap opened.
- **Full run with the CBF on CARLA (2026-12-03, tag `cbf1`, 50,031 steps, default settings): 0 collisions, but 16 timeouts.**

  | Left turn hard | Episodes | Success | Collision | Out of lane | Time limit | Avg speed (m/s) |
  |---|---|---|---|---|---|---|
  | Policy alone (Step 11) | 239 | 95.78% | 4.22% (10) | 0% | 0% | 2.98 |
  | With the CBF | 186 | 91.40% (170) | **0%** | 0% | 8.60% (16) | 2.57 |

  - Time limit counts as a failure: success means reaching the destination.
  - Collisions: 10 of 239 against 0 of 186 is unlikely to be chance (Fisher's exact test, p = 0.003). 0 of 186 still allows a true rate of up to 1.6% (95%).
  - The CBF changed 13,146 of the 50,031 actions (26%). Nothing passed the car condition at 8,228 steps (16%), in 92 of the 186 episodes.
  - h_car fell below 0 at some point in 95 of the 186 episodes, and below -0.5 m in 9. Below -0.5 m means the prediction, which assumes the worst speeds, saw both backups touching a car; no car was touched. So the collisions stayed at 0 although the filter often could not keep its own condition.
  - The 16 timeouts waited at the crossing: nothing passed the car condition at 172 to 349 of their 501 steps.
  - In simulation 6% of the drives ran out of time, here 8.6% (95% range 5.4 to 13.5%).
  - Results: `notes/results/cbf1/carla_left_turn_hard/`. The `cbf_smoke` folder is the first version's 500-step run.
- **Later:** get rid of the timeouts without adding collisions. Ideas: `--cbf-margin 0.3` (simulation: 2% instead of 6% ran out of time, 0 crashes in 220); tighter speed ranges for the planned cars. Some episodes may leave no safe gap before the time limit.
- **Not known yet:** how much the weak brake fit of two of the three cars matters.
- **Verify** on the laptop: `.venv/bin/pytest wm_pipeline -q` (229 passed).
