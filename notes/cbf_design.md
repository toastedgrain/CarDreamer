# Stage 4: the CBF safety filter

This note explains `wm_pipeline/cbf.py`: what it computes, why, and where each piece comes from in the three papers
we were given. Its first target is `carla_left_turn_hard`, where the pretrained policy collides in about 4% of
episodes (Step 11), and the goal is 0 collisions.

## Where it sits

```
O_t, l  ->  encoder E  ->  x_t  ->  actor pi  ->  u_nom  ->  CBF filter  ->  u_safe  ->  env.step(u_safe)
                                                              ^
                                    ground truth (every car's position, heading, velocity, outline, plan) + the route l
```

The world model never sees the ground truth. The filter never sees the latent x_t: it works on the simulator's state,
which is what lets it give a safety argument that doesn't depend on how good the world model is. The runner tells the
world model the action that was really executed (`a_prev = u_safe`), so its latent stays consistent when the filter
intervenes.

## The safe set

As the mentor framed it: safe set = {cars, road boundaries}, i.e.

    C = { states where the ego overlaps no other car }  ∩  { states where the ego is inside the road corridor }

Each part is written as a barrier function h with h(x) ≥ 0 exactly on that part.

**Cars: `h_car`.** A distance alone isn't enough: a car 10 m away closing at 8 m/s is less safe than one 5 m away
standing still. He et al. (arXiv 2103.12382) handle this for cars in the same lane with
h = gap − (v_rel)² / (2 a_l): the gap minus the distance needed to cancel the closing speed by braking. A left turn
has crossing and oncoming traffic, so we use the same idea in a form that works in 2D: simulate it.

    h_car(x) = max over backups b ∈ {brake, go} of  [ min over τ ∈ [0, 5 s], over other cars i, of clearance(ego_b(τ), car_i(τ)) ] − margin

- *brake*: the ego brakes to a stop along its route; *go*: it keeps accelerating along its route. Both use the
  measured response of this car, made deliberately weaker (below).
- The path starts along the ego's real heading and curves onto the route 4 m ahead (`RoutePath`), so the car's outline
  points where the car points.
- Other cars follow **their planned lane** (next section). A car without a known plan keeps its current velocity; if it
  is speeding up or slowing down, it is also predicted at its measured acceleration, and both futures have to be safe.
- clearance = distance between the cars' outlines, each outline covered by 5 circles (so it is a distance check, and
  slightly larger than the real box).
- So h_car ≥ 0 means: *from here, braking or going leaves at least `margin` (0.5 m) around every car for 5 s.*
  Taking the max over two backups matters at a left turn. If the ego has already entered a crossing lane, braking
  would leave it standing in a car's path, which CARLA's cars never yield to, and going is the safe backup.

**Where the other cars go: `planned_paths.py`.** On the left turn, a third of the traffic goes left, a third right and a
third straight. Predicting them in straight lines made the ego wait forever: standing looked unsafe at 533 of the 646
steps it stood there, and really was (a car closer than the 0.5 m margin) at 8.
- The other cars are driven by CARLA's Traffic Manager, and CarDreamer reads its plan for every car every step, to draw
  the orange lines in the BEV. The CBF uses the same plan, so it knows nothing the policy doesn't see.
- The plan is a few waypoints. The points between them come from walking along CARLA's lanes. Where the road splits
  beyond the plan, the car has to be avoided on every lane it could take.
- The car's speed is not in the plan. It may slow down (2 m/s², to a stop) or speed up (2 m/s², to 9 m/s); the fastest
  recorded car did 8.6. So at each moment it can be anywhere on a stretch of its lane, and the ego has to stay clear of
  the whole stretch.

**Never stop in a crossing: `off_the_lanes`.** The 5 s look-ahead alone let the ego stop in the middle of the crossing
while it was empty. Then a car came, because CarDreamer keeps sending new ones. Two rules fix that, the same ones human
drivers follow:
1. **Don't stop in a crossing.** Braking only counts as safe if the ego then stands clear of every lane that crosses its
   way, even while that lane is empty.
2. **Once you are in, drive out.** When braking would leave the ego standing in the crossing, driving on is the only safe
   way left, and it's only safe if the ego really does it. So the filter drives on even if the policy brakes.

The lanes come from CarDreamer's spawn point for the traffic.

An optional stronger rule (`--cbf-expect-new-cars 1`) also assumes that a new car may appear at that spawn point as soon
as CarDreamer allows it. It's off by default. In normal simulated conditions neither version crashed, and this one ran
out of time in 16% of drives instead of 6%. With conditions made worse on purpose, the default crashed in 3 of 210
drives and this one in 0 of 120.

**Road: `h_road`.** CarDreamer's own out-of-lane rule is distance from the route (episode ends at 3 m). We keep the
point the ego reaches in 0.5 s inside a 2.5 m corridor:

    h_road(x) = 2.5 m − distance(the point the ego reaches in 0.5 s if its wheel is straight from now on, route)

Looking ahead makes steering matter for h_road at the next step, the same reason the papers use a heading term. The
steering answers late, so the turn that is already under way is simulated over those 0.5 s.

## The condition and the optimization

We use the **discrete-time CBF** condition of Katriniok et al. (arXiv 2309.09268, Def. 2), because the env runs in
0.1 s steps:

    h(x_{k+1}) ≥ (1 − γ) · h(x_k),   γ ∈ (0, 1]   (γ_car = γ_road = 0.3)

h may shrink by at most 30% per step, so it approaches 0 but never crosses it (as long as the models hold). This is the
discrete version of ḣ ≥ −α h.

The filter then solves the CBF-QP objective

    u_safe = argmin_u ‖u − u_nom‖²  subject to the condition for h_car and for h_road

**over the 15 actions the agent has** (3 accelerations × 5 steering values). For each action it predicts x_{k+1} and
checks both conditions, then takes the closest action that passes (acc and steer each scaled by their range). With 15
candidates this is solved exactly, not approximately. Restricting to these 15 also keeps the world model's input a real
action it was trained on. A continuous QP (with `env.action.discrete: False`) is the natural next version, but the
pretrained actor and world model are discrete.

If u_nom passes, it is executed unchanged: the filter only acts when it has to. If nothing passes both conditions,
the road condition is dropped first (leaving the lane is better than a collision). If nothing passes the car condition
either, the better backup is driven: its acc command (brake or go) until something passes again, steered so that the road
condition holds if any steering does that. These cases are counted in the results (`cbf/infeasible_steps`).

## The models, and why there is a calibration step

- **Collisions.** Each car moves along its path, as in Katriniok et al.: the ego along its route, the others along their
  planned lanes.
  Steering doesn't enter h_car, because the route already says where the ego is going.
- **Road.** The kinematic bicycle in the linearized form of He et al. and Yuan et al. (arXiv 2310.06553), where the yaw
  rate is proportional to speed · steer.

Both are **late and gradual** (`ego_model.py`), which the first lab data showed (notes, Step 12):

    acceleration_k = carry · acceleration_{k−1} + now[c_k] + before[c_{k−1}] + drag · speed_k      (c = acc command)
    yaw_rate_k     = carry · yaw_rate_{k−1} + (now · steer_k + before · steer_{k−1}) · speed_k

So the ego's state x holds more than position, heading and speed: also its last acceleration, yaw rate and commands,
which the filter remembers from its own last step. A command still changes the car after the next step, and the backups
simulate that, so h(x_{k+1}) tells the candidate actions apart.

CarDreamer's commands are pedal positions, not accelerations (acc = +2 is throttle 2/3, −2 is brake 2/3), and the ego is
a random Audi every episode, so the numbers are **measured**, per car (recognized by its length).
`scripts/calibrate_cbf.py` drives pedal tests and 10 policy episodes without a filter, and fits by least squares. Every
fit is judged on an episode it has not seen. From those same errors come the backups' cautious values: braking weaker
than predicted by as much as the weakest fifth of real half-second brakings, and the same for accelerating.

It also reports how far the car strays from its route without a filter, to check the 2.5 m corridor against normal
driving.

## What's tested, and what isn't

On the laptop (`wm_pipeline/tests/test_cbf.py`), with the filter's own models standing in for CARLA:
- with nothing around, every one of the 15 actions passes unchanged;
- **a stopped car ahead, policy always accelerating:** without the filter it crashes; with it the car stops behind it,
  and only acceleration is changed;
- **a car crossing the route, policy always accelerating:** it crashes without the filter; with it the ego waits,
  then goes once the car has passed;
- **the ego's front already in a crossing lane, policy braking:** it crashes without the filter; with it the CBF
  overrules the brake and drives out of the car's path (the go backup);
- **policy steering off the road:** 8.8 m from the route without the filter, 2.35 m with it (corridor 2.5 m);
- the calibration recovers known late-and-gradual cars from synthetic episodes;
- a car that brakes weaker than the model by the expected amount still keeps its margin, and the last step's command,
  speed and turning change how safe the same spot is;
- a car that will turn off first is no danger, a car that will turn into the ego is, and a car that may do either has to
  be safe for both;
- standing on a crossing lane is unsafe even while it is empty, driving on over it is safe; once on it, the ego drives
  out even if the policy brakes;
- even when nothing is safe, the ego is steered back onto the road.

In a simulation with the traffic recorded on CARLA: see the notes (Step 12).

On CARLA (2026-12-03, left turn hard, 186 episodes): 0 collisions (the policy alone: 10 in 239), but 16 episodes ran out
of time, so the success rate fell from 95.78% to 91.40%. The plans were known 95% of the time. Details are in the notes
(Step 12). Still open: fewer timeouts, and how well the measured braking and throttle hold.

## Settings to tune if needed (all flags of `run_carla_eval.py`)

| Flag | Default | Raise it to | Cost |
|---|---|---|---|
| `--cbf-margin` | 0.5 m | keep more room around cars | more waiting, possible timeouts |
| `--cbf-horizon` | 5.0 s | see crossing cars earlier | more conservative |
| `--cbf-gamma-car` | 0.3 | react later and harder (lower: earlier, gentler) | — |
| `--cbf-max-offset` | 2.5 m | allow wider turns | less margin to CarDreamer's 3 m out-of-lane limit |
| `--cbf-plan-speed-up`, `--cbf-plan-slow-down` | 2 m/s² | be safe against cars that change speed harder | more waiting; at 3 m/s² many simulated drives ran out of time |
| `--cbf-plan-top-speed` | 9 m/s | be safe against faster cars | more waiting |
| `--cbf-expect-new-cars` | 0 | 1: also be safe against cars that have not spawned yet | more waiting (16% of simulated drives ran out of time, 6% without it) |

The trade-off to watch: removing collisions by waiting longer can turn some episodes into timeouts (500 steps).
