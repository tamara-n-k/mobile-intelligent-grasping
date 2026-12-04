# SAC training on 1 cube: results and next steps

Status as of 2026-12-02. Plan steps 5 ("training, quick version") and 6 ("training, MAPLE version") in [maple_adaptation_plan.md](maple_adaptation_plan.md).

## Summary

- **Result (Runs 5 and 6).** After fixing two problems in the environment, SB3 SAC reached **100% evaluation success (20/20) after 100k steps**, both with 4 parallel environments (Run 5) and with 8 (Run 6). In both runs the mean episode reward is 11.00 and the mean episode length is 3.00 steps, and the training rollouts also showed 100% success over the last logged iterations. Before the fixes, the best results were 70% with 4 environments and 55% with 8 (Runs 3 and 2).
- **Why the environment mattered.** A scripted oracle (`check_oracle.py`: perfect parameters, no learning) solved only 89/100 random tasks and 19/20 of the evaluation tasks before the fixes. That is an upper bound for any learned policy. Of the 11 failed oracle episodes, 10 were correct placements that the success predicate did not count because a finger still touched the cube, and 1 was a cube that spawned out of the arm's reach.
- **Number of parallel environments.** The same progression was run with 4 and with 8 environments: 0% at the start, 70% (4) and 55% (8) after the affordance score was changed, and 100% in both after the environment fixes. With 8 environments the same 100k steps took about 30% less wall time (8,584 s instead of 12,233 s). See [Effect of the number of parallel environments](#effect-of-the-number-of-parallel-environments).
- **How we got here.** After Run 3 (70%), the hypothesis was that primitive-level changes would close the gap to full-task success. Changing primitives and `env.py` together dropped success to 35% (Run 4). Each change was then tested on its own (B: Reach, C: Open, D: both) and all stayed at exactly the baseline's 70%, so the primitive-level checks were not what mattered. The next question was whether the environment capped what any policy can achieve, which led to the oracle and to the two environment fixes. See [How we got here](#how-we-got-here-from-primitive-changes-to-the-oracle).
- **4 cubes with fixed goals (Runs 7–11).** A new variant, `fixed_goals`, gives every cube its own fixed destination and random start positions. The oracle solves it (100/100), but no run has learned it: **0% evaluation success in all five runs.** In Runs 7 and 8 (100k and 500k steps) the policy never chose `reach` and alternated `grasp` and `open`. Three changes were then tested one after another, each for 100k steps: a reach snap to the goal (Run 9), a curriculum in which training episodes start with only 1–4 cubes left to place (Run 10), and a port of MAPLE's hybrid policy and trainer with a separate entropy for the primitive choice (Run 11). None of them reached evaluation success. Run 10 is the only run with a clear trend: the share of `reach` rose to 0.46 in the last training logs and 11% of the (partly easier) training episodes were solved, so it may simply be too short. See [Four cubes with fixed goals](#four-cubes-with-fixed-goals-runs-711). A diagnosis of the Run 11 policy after training showed that its critic rates "reach onto the exact goal" *below* `open` in held states: the successful sequence was almost never in the replay buffer.
- **Hybrid SAC on 1 cube (Runs 12–15).** To separate trainer problems from 4-cube problems, the hybrid trainer was run on the 1-cube task that SB3 solves. With MAPLE's entropy schedule and reward scale 1 (Run 12), it reached **0% evaluation success in 100k steps**; training success only began at about 95k. With reward scale 5 (Run 13) it reached **50% evaluation success at 10k steps**, faster than any earlier run, then collapsed: the forced high-entropy phase drove `alpha_s` from 1 to 46 and the mean Q-value to about 1,800, and grasp success fell from 0.84 to 0.16. Shortening the high-entropy phase to 10k steps (Run 14) kept the critic stable, but the policy then stopped finishing episodes (training success 65% at 13k, 3% at 20k): the entropy bonus in the critic target acted as a reward for staying alive. **With the entropy term removed from the critic target (Run 15), the hybrid trainer reached 100% evaluation success at 25k steps and held it at every evaluation up to 50k**, with the optimal episode length of 3. SB3 needed 65k steps. All three failures came from the entropy bonus in the critic target, not from the hybrid policy structure. See [Hybrid SAC on one cube](#hybrid-sac-on-one-cube-runs-1215).
- **4 cubes with the fixed hybrid trainer (Run 16).** With Run 15's settings and the curriculum, training success rose to 74% in 150k steps, and the stochastic policy solves **42% of full 4-cube tasks** (100 tasks), the first 4-cube successes of any run, without demonstrations. The deterministic evaluation stays at 0%: wasted steps become loops that last until the step limit. A step-by-step analysis found two causes: grasp targets just outside the 2 cm snap, which the affordance hardly penalises (35 of 58 failures), and repeated reaches at the goal instead of `open` (22 of 58). No cube was lost, and no grasp inside the snap failed. Next: the step count in the observation (Run 17), then a grasp affordance matched to the snap (Run 18). See [Run 16](#run-16-4-cubes-fixed-trainer-curriculum).
- **4 cubes: step count and snap-matched grasp affordance (Runs 17 and 18).** With the step count in the observation and truncation as terminal (Run 17), the reach-repeat loops largely disappeared and the deterministic policy solves **57% of 100 full 4-cube tasks**. With a grasp affordance that is 1 inside the snap and drops steeply outside (Run 18), it solves **78% deterministically** (17/20 evaluation tasks, 85% at the last evaluation), with 14.1 steps per success and no cube lost. Most remaining failures are loops of grasps aimed between two neighbouring cubes: the unimodal parameter head averages between equally good cubes, and never misses when only one cube is left. Widening the grasp snap to 3.5 cm raises the same policy to 90% without retraining. Next: a wider snap or an object-centric grasp, and a longer run. See [Runs 17 and 18](#run-17-step-count-in-the-observation).
- **Primitive modifications (B, C, D, Run 4).** Reach verification (B), the Open held-object check (C) and their combination (D) all finished at 70%, and a larger combined implementation (Run 4) reached only 35%. These runs used the old environment, so their negative result applies to it. The original `primitives.py`, `env.py` and `check_primitives.py` were restored from commit `5cd8bda`.
- **Caveats.** One training seed and 20 evaluation episodes. With 20/20 successes the 95% lower confidence bound is about 84%. Confirm with more evaluation seeds and additional training seeds before claiming a perfect result (see [Next steps](#next-steps)).

## Setup

| Item | Value |
|---|---|
| Script | `youbot_pnp/scripts/train_sac.py`; results in `runs/<name>/` |
| Task | `YouBotPnPEnv(n_cubes=1, variant="random")`, up to 5 primitives per episode † (Runs 7 and 8: `n_cubes=4, variant="fixed_goals"`, up to 20 primitives) |
| Algorithm | SB3 SAC, `MlpPolicy` [256, 256], flat 7-dim action (argmax of the first 3 values picks the primitive) |
| Training | 100k primitive steps, 4 or 8 parallel envs depending on the run (`SubprocVecEnv`; see [the table by number of environments](#effect-of-the-number-of-parallel-environments)), 5k random warm-up steps, 1 gradient step per transition, `ent_coef="auto"` † |
| Evaluation | Every 5k steps on 20 fixed tasks (seeds 10000–10019, never used for training), deterministic policy † |
| Wall time | About 2.4–3.4 hours per 100k steps (Run 3: 10,893 s; Run 5, 4 envs: 12,233 s at about 8 fps; Run 6, 8 envs: 8,584 s at about 11 fps) |

† Taken from the documentation of the earlier runs; confirm it is unchanged for Run 5.

## Run 1: state-based reward → reward hacking

Run directory: `runs/sac_1cube_random_s0_1117_1910`

The reward paid for the current state at every step: +1 per placed cube, and `0.25 + 1 − tanh(10 d)` while a cube is held.

| Metric (100k steps) | Value |
|---|---:|
| `eval/success_rate` | **0%** |
| `eval/mean_reward` | 5.13 |
| Episode length | always 5 |
| `chosen_grasp / reach / open` | 0.2 / 0.8 / **0** |

The policy learned to grasp the cube, carry it to the goal and then keep holding it with 4 reaches, never opening. Hand-picked actions on 10 seeds confirmed the cause:

| Sequence | Return | Solved |
|---|---:|---:|
| grasp, reach ×4 (hold at the goal) | 5.31 | 0/10 |
| grasp, reach, open (place) | 11.54 | 9/10 |

Placing paid twice as much, but the policy never discovered it. A random reach lands within 1 cm of the goal only about 0.75% of the time, so the +10 for placing never appeared during exploration. Holding, meanwhile, paid a safe ~1.25 per step. Once exploration dropped (`ent_coef` 0.035), the policy stayed there.

## Run 2: potential-based reward → 55%

Run directory: `runs/sac_1cube_potential_s0`

The reward now pays only for **progress**, `Φ(after) − Φ(before)`:

- Φ = 1 per placed cube, plus up to `0.25 + 0.5 · (1 − tanh(10 d))` for a held cube at distance `d` from its goal (at most 0.75 < 1).
- +10 when all cubes are placed.
- −0.1 for a failed primitive.
- −5 for a cube that falls off the table.
- −λ · (1 − aff) affordance penalty.

Holding still now earns 0. The same hand-picked check:

| Sequence | Return | Solved |
|---|---:|---:|
| grasp, reach ×4 (hold at the goal) | 0.74 | 0/10 |
| grasp, reach, open (place) | 9.90 | 9/10 |
| grasp, open, … (drop at the start) | −3.00 | 0/10 |

### Learning curve (eval on the 20 fixed tasks)

| Steps | Success | Episode length | Mean reward |
|---|---:|---:|---:|
| 5k–35k | 0% | 5.0 | −3.4 → −0.4 |
| 40k–60k | 0–10% | 5.0 | around 0 |
| 65k–80k | 15–25% | 4.7 → 4.5 | 1.5–2.9 |
| 85k–95k | 35–45% | 4.3 → 4.1 | 3.9–5.0 |
| **100k** | **55%** | **3.9** | **6.0** |

There was no success for 35k steps, until the policy discovered "open at the goal". From then on, success rose steadily and had not levelled off when the run ended.

Final training statistics: `aff` 0.97, `success_grasp` 0.91, `success_reach` 1.0, `chosen_grasp / reach / open` 0.41 / 0.36 / 0.23, `ent_coef` 0.024.

### Failure analysis (final model, 20 eval tasks)

"Reach error" is the distance of the reach target to the goal.

| Seed | Result | Final distance | Primitive sequence |
|---|---|---:|---|
| 10000 | solved | 4.4 mm | grasp → reach (4 mm) → open |
| 10001 | solved | 9.5 mm | grasp → reach (9 mm) → open |
| 10002 | failed | 10.0 mm | grasp → reach (13 mm) → open → grasp → reach (10 mm) → *out of steps* |
| 10003 | solved | 7.9 mm | grasp → reach (9 mm) → open |
| 10004 | failed | 112 mm | grasp → open → grasp → open → grasp |
| 10005 | solved | 6.3 mm | grasp → reach (6 mm) → open |
| 10006 | solved | 7.2 mm | grasp → reach (6 mm) → open |
| 10007 | solved | 5.8 mm | grasp → reach (6 mm) → open |
| 10008 | failed | 222 mm | grasp → reach (222 mm) → open → grasp → open |
| 10009 | solved | 7.7 mm | grasp → reach (7 mm) → open |
| 10010 | failed | 4.6 mm | grasp → reach (11 mm) → open → grasp → reach (4 mm) → *out of steps* |
| 10011 | solved | 6.7 mm | grasp → reach (6 mm) → open |
| 10012 | failed | 216 mm | grasp → reach (216 mm) → open → grasp → open |
| 10013 | failed | 17.9 mm | grasp → reach (2 mm) → open (finger still touching) → grasp FAIL → grasp FAIL |
| 10014 | solved | 8.3 mm | grasp → reach (6 mm) → open |
| 10015 | failed | 223 mm | grasp → reach (223 mm) → open → grasp → open |
| 10016 | solved | 4.4 mm | grasp → reach (4 mm) → open |
| 10017 | solved | 6.7 mm | grasp → reach (6 mm) → open |
| 10018 | solved | 9.5 mm | grasp → reach (8 mm) → open |
| 10019 | failed | 11.2 mm | grasp → reach (13 mm) → open → grasp → reach (11 mm) → *out of steps* |

> **TODO: check the counts.** This table lists 12 solved and 8 failed tasks (60%). The evaluation reported 55% (11/20), and the text below mentions 11 solved tasks and 9 failures. Either one row is mislabelled or the table comes from a different checkpoint than the 55% evaluation.

Four failure causes:

1. **Reach is barely precise enough (main cause).** A cube counts as placed within `PLACE_TOL = 10 mm`. All 11 solved tasks had a reach error of 4–9.5 mm, and 4 of the 9 failures missed by 10–13 mm. The reward barely distinguishes 4 mm from 13 mm (affordance 1.0 vs 0.92, Φ differs by 0.04), so the policy learns precision only from the sparse +10.
2. **No room for a retry.** With `max_steps = 5`, a failed attempt (3 steps) leaves only 2 steps, and a retry needs 3. Seeds 10002, 10010 and 10019 retried correctly but ran out of steps. For the same reason, training never rewards recovery.
3. **Some goals not learned yet (3 tasks).** In 10008, 10012 and 10015 the reach goes about 22 cm off, and in 10004 the policy opens without reaching. This is likely to improve with more training.
4. **Finger still touching after open (1 task).** In 10013 the reach was at 2 mm, but a finger still touched the cube after `open`, so `_is_placed` was false and the policy grasped again and pushed the cube away. Run 5 shows this was a general problem of the success predicate, not a single case (see below).

## Run 3: SAC training with the original primitives → 70%

Run directory: `runs/sac_1cube_random_s0_1119_0124` · Script: `youbot_pnp/scripts/train_sac.py` · Training steps: 100,000

This run improved the evaluation result from 55% to **70%**. Success in the training logs varied between 70% and 76% over the final iterations rather than improving at every checkpoint.

> **Note.** The logs alone do not show whether the reward function or the episode configuration changed relative to Run 2. Record the reward configuration and environment parameters before making a direct causal comparison.

### Final evaluation

| Metric | Value |
|---|---:|
| `eval/success_rate` | **70%** |
| `eval/mean_reward` | 7.79 ± 4.90 |
| `eval/mean_ep_length` | 3.60 ± 0.92 |
| `primitives/aff` | 0.991 |
| `primitives/success_grasp` | 0.941 |
| `primitives/success_reach` | 1.000 |
| `primitives/success_open` | 1.000 |
| `primitives/failure_rate` | 0.0208 |
| `primitives/chosen_grasp` | 0.354 |
| `primitives/chosen_reach` | 0.333 |
| `primitives/chosen_open` | 0.313 |
| `train/ent_coef` | 0.0194 |
| `train/actor_loss` | −8.89 |
| `train/critic_loss` | 0.517 |
| `train/learning_rate` | 0.0003 |
| `train/n_updates` | 94,996 |

### Behaviour near 100k steps

The first five rows come from the training logs; the last row is the final evaluation.

| Total timesteps | Success rate | Episode reward | Episode length | Aff | Failure rate |
|---:|---:|---:|---:|---:|---:|
| 99,660 | 74% | 8.17 | 3.53 | 0.947 | 0.0526 |
| 99,732 | 76% | 8.37 | 3.50 | 0.956 | 0.0556 |
| 99,800 | 73% | 8.05 | 3.56 | 0.972 | 0.0147 |
| 99,880 | 73% | 8.01 | 3.56 | 0.952 | 0.0500 |
| 99,952 | 70% | 7.69 | 3.62 | 0.955 | 0.0694 |
| **100,000 (evaluation)** | **70%** | **7.79** | **3.60** | **0.991** | **0.0208** |

### Interpretation

Compared with Run 2:

- Evaluation success: 55% → **70%** (+15 points).
- Mean evaluation reward: 6.0 → 7.79.
- Mean episode length: 3.9 → 3.60 steps.
- Grasp success: 0.91 → 0.941.
- Affordance: 0.97 → 0.991.

The target of more than 80% was not reached. The most interesting observation was the gap between primitive-level success (reach and open 100%, grasp 94.1%) and full-task success (70%). A primitive can finish successfully without completing the intended task. Run 5 shows that part of this gap came from how the environment decided that a cube was placed.

The three primitives were chosen at similar frequencies (0.354 / 0.333 / 0.313), so there was no sign that the policy had stopped using one of them.

### OMPL / nanobind shutdown warning

At the end of the run the process printed warnings such as `nanobind: leaked 6 instances!`, listing OMPL planners, state spaces, validity checkers and problem definitions. This looks like a reference-management warning from the Python bindings at shutdown. It is not evidence of a training failure and does not explain the 70% success rate. Investigate it separately only if it causes resource accumulation or affects repeated runs.

## Follow-up investigation: primitive modifications (B–D and Run 4)

### Objective

After Run 3 reached 70% evaluation success, the goal was to exceed 80%. The working hypothesis was that changes to the hierarchical primitives could improve task completion by verifying grasp retention and release, and by making placement more robust.

Experiments B, C and D were all based on the original code at commit `5cd8bda`. They used the same SAC configuration and evaluation procedure as the baseline (A): seed 0, 100k training steps, evaluation every 5k steps on the fixed evaluation set. `train_sac.py` and `affordance.py` had no diff against `5cd8bda` between the baseline and the `hrl` implementation.

### Experiment B: Reach contact verification

Change in `youbot_pnp/rl/primitives.py`. The original Reach movement was kept, but its two movement calls were combined into one success result. If either movement failed, Reach returned `False`. If an object was held, Reach also checked that both fingers were still in contact after the placement movement:

```python
success = (
    self.task.execute_move(q_app, held, finger_pos=fp) and
    self.task.execute_move(q_drop, held, linear=True, finger_pos=fp)
)

if not success:
    return False

if held is not None:
    return all(finger_contacts(self.robot, held))

return True
```

The recovery behaviour stayed as `pass`, so a failed Reach does not open the gripper and drop the object.

**Result:** 70% final evaluation success, the same as baseline A. The saved evaluation arrays (`timesteps`, `results`, `ep_lengths`) are exactly identical to A (maximum difference 0), so this check produced no observable change in the evaluated learning trajectory.

### Experiment C: Open held-object check

Change in `youbot_pnp/rl/primitives.py`. Open records whether an object was held before opening, and returns `True` only if one had been:

```python
def _run(self, target=None):
    held = self.held()
    self._open()
    return held is not None
```

This experiment did not include storing the placement approach, a post-release retraction or a release-contact check.

Run directory: `runs/sac_1cube_random_s0_held_verification/`

C changed the evaluation reward trajectory relative to A, with higher mean rewards at several intermediate checkpoints, but it did not improve final task success: both finished at 70%. Its `results` and `ep_lengths` arrays are not identical to A.

### Experiment D: combined Reach and Open checks

D combined exactly B and C: Reach checks that both fingers remain in contact after the placement movement, and Open checks that an object was held before opening. It did not include the shared context, the stored `q_app`, the post-open retraction or the release verification of Run 4.

Run directory: `runs/sac_1cube_random_s0_reach_held_verification/`

**Final evaluation at 100k steps (C and D gave the same values):**

| Metric | Value |
|---|---:|
| Evaluation success | 70% (14/20) |
| Mean evaluation reward | 7.82 ± 4.82 |
| Mean episode length | 3.60 ± 0.92 |
| Affordance (`aff`) | 0.917 |
| Failure rate | 0.125 |
| `chosen_grasp` | 0.450 |
| `chosen_open` | 0.175 |
| `chosen_reach` | 0.375 |
| `success_grasp` | 0.722 |
| `success_open` | 1.000 |
| `success_reach` | 1.000 |

**Checkpoint-by-checkpoint comparison of C and D.** The `evaluations.npz` files were compared at every common checkpoint from 5,000 to 100,000 steps. Mean reward (`results.mean(axis=1)`) and mean episode length (`ep_lengths.mean(axis=1)`) are exactly equal at all 20 checkpoints; the maximum absolute difference is 0.0 for both. The table shows the checkpoints up to 90k.

| Steps | Mean reward (C = D) | Mean length (C = D) |
|---:|---:|---:|
| 5,000 | −3.399 | 5.00 |
| 10,000 | −2.396 | 5.00 |
| 15,000 | −0.638 | 5.00 |
| 20,000 | −0.217 | 5.00 |
| 25,000 | 0.491 | 4.90 |
| 30,000 | −0.271 | 5.00 |
| 35,000 | 1.512 | 4.70 |
| 40,000 | 2.098 | 4.60 |
| 45,000 | 1.590 | 4.70 |
| 50,000 | 3.639 | 4.35 |
| 55,000 | 3.474 | 4.40 |
| 60,000 | 8.240 | 3.50 |
| 65,000 | 7.138 | 3.75 |
| 70,000 | 9.237 | 3.30 |
| 75,000 | 7.868 | 3.60 |
| 80,000 | 7.342 | 3.70 |
| 85,000 | 7.843 | 3.60 |
| 90,000 | 8.883 | 3.40 |

This shows that the aggregated mean reward and episode-length curves are identical. It does not by itself show that every individual evaluation episode in the two files is identical.

**Conclusion from D:** adding Reach verification to the Open check did not change the measured mean evaluation curves or the final success relative to C. The combined isolated checks did not improve the 70% baseline.

### Run 4: extended implementation and regression

Run directory: `runs/sac_1cube_random_s0_1119_0731/`

This implementation went beyond B and C. The runtime changes between `5cd8bda` and branch `hrl` were concentrated in `primitives.py` and the context plumbing in `env.py`.

Changes included:

- `Primitive.__init__` accepted an optional shared context dictionary.
- `env.py` created `self.context`, passed it to `Grasp`, `Reach` and `Open`, and cleared it on reset.
- Reach stored the placement approach configuration as `self.context["place_approach"]`.
- Reach returned failure if either movement failed, and verified finger contacts when carrying an object.
- Open checked that an object was held before opening.
- Open retrieved the stored placement approach and executed a retraction with the gripper open.
- Open checked that finger contact with the object had ended after opening.
- Open's `_recover()` was overridden with `pass`, instead of using the inherited recovery that opens the gripper.

The inspected `env.py` diff was limited to creating, passing and resetting the context. It showed no change to the observation space, action space, reward, affordance or termination logic. The altered physical sequence was implemented in the primitives.

**Final evaluation at 100k steps:**

| Metric | Value |
|---|---:|
| Evaluation success | 35% (7/20) |
| Mean evaluation reward | 3.4683 |
| Mean episode length | 4.30 |
| Affordance (`aff`) | 0.86296 |
| Failure rate | 0.03125 |
| `chosen_grasp` | 0.4375 |
| `chosen_open` | 0.375 |
| `chosen_reach` | 0.1875 |
| `success_grasp` | 1.000 |
| `success_open` | 0.9167 |
| `success_reach` | 1.000 |

The learning curve stayed at 0% success through 40k steps, reached only 10% at 75k and finished at 35%, against 70% for baseline A at 100k steps. The run combined several changes (shared-context handoff, retraction after opening, release verification and a changed Open recovery), so the evidence does not identify which of them caused the regression. Attributing it to one of them would need further ablation.

### Conclusion and decision

| Experiment | Change | Final success | Note |
|---|---|---:|---|
| A | Baseline (original primitives, `5cd8bda`) | 70% | Control |
| B | Reach contact verification | 70% | Evaluation arrays identical to A |
| C | Open held-object check | 70% | Different intermediate trajectory, same final success |
| D | B + C | 70% | Mean reward and length curves identical to C at all 20 checkpoints |
| Run 4 | Extended implementation | 35% | Clear regression; cause not isolated |

The hypothesis that primitive-level verification would raise SAC task success above the 70% baseline was **not supported**. The line of changes was discontinued, and these files were restored from commit `5cd8bda`:

- `youbot_pnp/rl/primitives.py`
- `youbot_pnp/rl/env.py`
- `youbot_pnp/scripts/check_primitives.py`

Keep the experiment run directories and this report so the negative result stays documented and reproducible. The rollback must not discard unrelated documentation, videos or experiment data.

> **Note (added after Run 5).** B, C, D and Run 4 were all trained and evaluated with the original success predicate (`not any(finger_contacts)`) and the original task generator. Run 5 shows that this environment capped any policy at about 89–95% on 1 cube, so these results apply to that environment. They were not repeated with the fixed one.

## How we got here: from primitive changes to the oracle

This is the order of events that led to the environment fixes. The sections above list the experiments by type, not in time. † Confirm the order against the run timestamps.

1. **Starting point (Run 3, 70%).** Primitive-level metrics were close to perfect (reach and open 100%, grasp 94.1%), but full-task success was 70%. A primitive can report success without the task being completed, so the gap had to come from somewhere other than the policy's choice of primitives.
2. **Hypothesis.** Changes to the primitives (checking that the cube is still held after reach and that it was held before open, retracting after open) could close the gap. These changes were implemented **together with changes in `env.py`** (the shared context between primitives). This is Run 4.
3. **Regression (Run 4, 35%).** Success dropped from 70% to 35%. Because several changes had been mixed, the cause could not be identified.
4. **One change at a time (B, C, D).** Each change was then implemented on its own on top of the original code: Reach verification (B), Open held-object check (C) and both together (D). All three finished at **exactly 70%**, the same as the baseline (B's evaluation arrays are identical to the baseline's, and the C and D curves are identical at all 20 checkpoints).
5. **Conclusion.** The primitive-level checks did not explain or improve the result, so the lever was elsewhere. The environment (what it decides, and how) appeared to matter much more for training than expected. Run 4's own drop is not explained by this: its cause was not isolated, because it combined several changes.
6. **New question.** If the primitives with perfect parameters cannot reliably solve the task, no policy can reach 100% however it is trained. The tool to answer this is a perfect scripted policy: the oracle.
7. **Result.** The oracle showed that the environment capped success at about 89–95% with 1 cube and 67% with 4 cubes. It pointed to the exact causes (see below), which were fixed in `env.py` and `task_generator.py` without touching the primitives. SAC then reached 100% with 4 and with 8 environments (Runs 5 and 6).

## The oracle: `check_oracle.py`

### Motivation

After B, C and D, the remaining 30% could be caused by the policy (it chooses poorly) or by the environment (the task cannot always be solved, or a correct solution is not counted). The SAC logs cannot separate the two. The policy only chooses a primitive and a target. The execution of the primitive and the decision that a cube is "placed" (`_is_placed`) belong to the environment. If those fail with perfect parameters, no learned policy can do better. A perfect scripted policy is the standard control for this: an upper bound.

There is a second reason. A 4-cube task needs 12 primitives (3 per cube). If each primitive succeeds with probability p, the task succeeds with about p¹²: 0.97 gives 69% and 0.99 gives 89%. Small per-primitive failures multiply.

### What the script does

`youbot_pnp/scripts/check_oracle.py` plays a perfect policy through `env.step()`:

- It reads the true cube and goal positions from the simulator.
- If no cube is held, it runs `grasp` on the first unplaced cube. If one is held and it is more than 2 cm from its goal, it runs `reach` to the goal. Otherwise it runs `open`.
- It builds the action by inverting `_to_workspace`, so it goes through the same primitives, success predicate and episode rules as SAC.
- It prints one line per seed and a summary with the number of solved tasks and the first failing primitive of each failed episode.

```bash
python youbot_pnp/scripts/check_oracle.py --cubes 1 --seeds 100
python youbot_pnp/scripts/check_oracle.py --cubes 1 --first-seed 10000 --seeds 20   # the evaluation seeds
python youbot_pnp/scripts/check_oracle.py --cubes 4 --seeds 60
```

Reading a line: `g+ r+ o+` is grasp, reach and open, each successful (`-` is a failed primitive). If more primitives follow a successful `g+ r+ o+`, the environment did not count the cube as placed.

### Results, step by step

**1 cube (`random`).**

| Environment | Seeds 0–99 | Evaluation seeds 10000–10019 |
|---|---:|---:|
| Original | 89/100 (89%) | 19/20 (95%) |
| `_is_placed` with `not all` (seeds 0–39 only) | 40/40 ‡ | not measured |
| `not all` + x limit in the generator | 100/100 ‡ | 20/20 ‡ |

**4 cubes (`random`).** The number of seeds differs between rows, so compare them with care.

| Environment | Solved |
|---|---:|
| Original | 10/15 (67%) ‡ |
| + `not all` | 24/30 (80%) ‡ |
| + x limit in the generator | 53/60 (88%) ‡ |
| + vertical Cartesian rise instead of the joint-space `servo_to` in `_free_start` | 60/60 (100%) ‡ |

‡ Measured on a separate copy of the repo (MuJoCo 4.0.1, Python 3.12). **TODO:** repeat locally. The 4-cube fixes (the vertical rise) have **not** been applied to the training environment yet.

### What it revealed

1. **Correct placements that were not counted.** `_is_placed` required that no finger touched the cube. After `open`, the cube was 1–4 mm from the goal, but one finger still touched it. The oracle then tried to grasp again. In the 100 random seeds (original environment):

   | Pattern | Seeds | Meaning |
   |---|---|---|
   | `g+ r+ o+ g- g-` | 7, 12, 48, 65, 87, 91, 97 (and evaluation seed 10006) | Placed correctly, not counted, regrasp fails |
   | `g+ r+ o+ g+ r+` | 30, 53, 69 | Placed correctly, not counted, second cycle runs out of steps |
   | `g+ r+ o+ g-` (solved) | 46, 63 | Same cause, but the failed regrasp opened the gripper and the cube then counted |
   | `g- g- g- g- g-` | 55 | The cube spawned out of reach (next point) |

   Fix: `not all(finger_contacts(...))`, the same rule `_held_cube` uses.

2. **Cubes that spawned out of reach.** The far row (x = 0.93) had ±1 cm of jitter. In a test over positions, the arm reached every position with x ≤ 0.93, but at x ≥ 0.935 the far corners (y ≈ 0.25 and 0.45) failed for every yaw, mostly because the approach pose above the cube had no IK solution. Seed 55 spawned at (0.934, 0.448). Fix: `X_REACH_MAX = 0.93` in the task generator.

3. **A finger dragging a placed cube (4 cubes).** After `open` a finger still touched the cube. `_free_start` saw that as a collision and moved the arm with a direct joint-space `servo_to`, without ignoring the cube. In two seeds the cube moved 20.1 and 20.5 mm (to x ≈ 0.947, out of reach). `execute_move(..., linear=True)` is a straight line in joint space, not a vertical rise. Fix: a vertical Cartesian rise of the TCP.

### How it helped the training

- It showed that the environment capped success at about 89–95% (1 cube), so Run 3's 70% was well below a ceiling that was itself not 100%.
- It pointed to the exact code (`_is_placed`, the task generator) instead of more primitive or SAC changes.
- It is cheap (minutes) compared with a training run (2.4–3.4 hours), so it can be run before every training to check that the ceiling is 100%.
- After the fixes, SAC reached 100% evaluation success with 4 and with 8 environments.

### Limits

- The oracle uses perfect parameters. It measures the ceiling of the environment, not the quality of a policy. For example, it does not show how precise the policy's reach target is.
- That the fixes caused SAC's improvement is very likely but not isolated. The runs have one training seed each, and the fixes were not tested one at a time.
- Only the `random` variant with 1 and 4 cubes has been tested.

## Run 5: environment fixes, 4 environments → 100%

Run directory: `runs/sac_1cube_random_fifth_evaluation` · Script: `youbot_pnp/scripts/train_sac.py` · Training steps: 100,000 · Parallel environments: 4 · Wall time: 12,233 s (about 3.4 h, 8 fps)

Command:

```bash
python -m youbot_pnp.scripts.train_sac --steps 100000 --envs 4 --cubes 1 --variant random \
    --learning-starts 5000 --utd 1 --eval-every 5000 --seed 0 --name sac_1cube_random_fifth_evaluation
```

Run 5 uses the original primitives and the same reward, affordance and SAC settings as Run 3 †. The only change is in the environment (two fixes, described below).

† Confirm these were left unchanged.

### Why: the oracle

The oracle (`check_oracle.py`; see [The oracle](#the-oracle-check_oraclepy)) gives the highest success that any policy could reach in this environment. On the tasks used by these runs:

| Tasks (1 cube, `random`) | Before the fixes | After the fixes |
|---|---:|---:|
| Seeds 0–99 | 89/100 (89%) | 100/100 (100%) ‡ |
| Evaluation seeds 10000–10019 | 19/20 (95%) | 20/20 (100%) ‡ |

‡ Measured on a separate copy of the repo (MuJoCo 4.0.1, Python 3.12). **TODO:** re-run `check_oracle.py` locally after the fixes and record the result.

Before the fixes, the oracle failed in 11 of the 100 random tasks and in 1 of the 20 evaluation tasks. Two causes:

1. **Correct placements that were not counted (10 of the 11 failures, and evaluation seed 10006).** The sequence `grasp → reach → open` succeeded and the cube ended 1–4 mm from the goal, but one finger still touched it, so `_is_placed` returned `False` (it required that *no* finger touched the cube). The oracle then tried to grasp again and either failed or ran out of steps (seeds 7, 12, 30, 48, 53, 65, 69, 87, 91, 97). Seeds 46 and 63 were affected in the same way but ended solved after a failed regrasp.
2. **A cube that spawned out of reach (seed 55).** The cube started at (0.934, 0.448), in a far corner where the arm cannot reach the approach pose above the cube. The first grasp failed on every attempt.

### Environment fixes applied before Runs 5 and 6 †

| File | Change | Reason |
|---|---|---|
| `youbot_pnp/rl/env.py`, `_is_placed` | `not any(finger_contacts(...))` → `not all(finger_contacts(...))` | A cube counts as placed unless *both* fingers still hold it. This is the same rule `_held_cube` uses. |
| `youbot_pnp/tasks/task_generator.py` | New `X_REACH_MAX = 0.93`; the x jitter of a start position is clamped so that x ≤ 0.93 | In a separate test, the arm reached every tested position with x ≤ 0.93, but cubes at x ≥ 0.935 in the far corners (y ≈ 0.25 or 0.45) failed for every yaw. Only the far row (x = 0.93) is affected. |

† Confirm these are the changes that were applied. `primitives.py`, the reward, the affordance and the SAC settings are unchanged.

The evaluation tasks change slightly because of the x clamp, and the success predicate is different. Results of Run 5 are therefore **not directly comparable** with Runs 1–4.

### Final evaluation (100k steps)

| Metric | Value |
|---|---:|
| `eval/success_rate` | **100%** (20/20) |
| `eval/mean_reward` | 11.00 ± 0.00 |
| `eval/mean_ep_length` | 3.00 ± 0.00 |
| `primitives/aff` | 0.997 |
| `primitives/success_grasp` | 1.000 |
| `primitives/success_reach` | 1.000 |
| `primitives/success_open` | 1.000 |
| `primitives/failure_rate` | 0 |
| `primitives/chosen_grasp` | 0.346 |
| `primitives/chosen_reach` | 0.327 |
| `primitives/chosen_open` | 0.327 |
| `train/ent_coef` | 0.0141 |
| `train/actor_loss` | −10.1 |
| `train/critic_loss` | 0.0782 |
| `train/learning_rate` | 0.0003 |
| `train/n_updates` | 94,996 |

> **Note.** All 20 evaluation episodes lasted exactly 3 steps, so if `primitives/*` covered only those episodes, each `chosen_*` value would be 0.333. The reported 0.346 / 0.327 / 0.327 suggests that the `PrimitiveStats` callback averages over recent steps, not only over the evaluation episodes. The 20 evaluation episodes give 60 primitive steps, so every fraction would be a multiple of 1/60, and 0.346 is not. Check this before quoting these values as evaluation metrics.

### Behaviour near 100k steps

The first five rows come from the training logs; the last row is the final evaluation. SB3 prints the episode reward rounded, so the exact value is not known.

| Total timesteps | Success rate | Episode reward | Episode length | Aff | Failure rate | Critic loss |
|---:|---:|---:|---:|---:|---:|---:|
| 99,708 | 100% | 11 | 3 | 0.994 | 0 | 0.0499 |
| 99,768 | 100% | 11 | 3 | 0.995 | 0 | 0.0495 |
| 99,828 | 100% | 11 | 3 | 0.995 | 0 | 0.0439 |
| 99,888 | 100% | 11 | 3 | 0.994 | 0 | 0.0433 |
| 99,948 | 100% | 11 | 3 | 0.996 | 0 | 0.0354 |
| **100,000 (evaluation)** | **100%** | **11.00** | **3.00** | **0.997** | **0** | **0.0782** |

### Learning curve (eval on the 20 fixed tasks)

From `runs/sac_1cube_random_fifth_evaluation/evaluations.npz`.

| Steps | Success | Mean reward | Mean length |
|---:|---:|---:|---:|
| 5,000 | 0% | −3.36 | 5.00 |
| 10,000 | 0% | −2.43 | 5.00 |
| 15,000 | 0% | −0.67 | 5.00 |
| 20,000 | 10% | 0.79 | 4.80 |
| 25,000 | 5% | 0.26 | 4.90 |
| 30,000 | 20% | 1.97 | 4.60 |
| 35,000 | 20% | 2.05 | 4.60 |
| 40,000 | 10% | 1.25 | 4.80 |
| 45,000 | 40% | 4.48 | 4.40 |
| 50,000 | 45% | 5.09 | 4.10 |
| 55,000 | 60% | 6.66 | 3.80 |
| 60,000 | 60% | 6.72 | 3.80 |
| 65,000 | 100% | 10.99 | 3.00 |
| 70,000–95,000 | 100% | 10.99–11.00 | 3.00 |
| **100,000** | **100% (20/20)** | **11.00** | **3.00** |

Success first appears at 20k steps and reaches 100% at 65k, where it stays until the end.

### Interpretation

- **What the numbers show.** An episode reward of 11.00 corresponds to the +1 progress for the placed cube plus the +10 terminal reward, with an affordance penalty close to zero (aff ≈ 0.997). Together with episodes of exactly 3 steps and `chosen_*` ≈ 1/3 each, this is consistent with the policy running `grasp → reach → open` in every episode. Success is 100% both in the evaluation and in the last training rollouts.
- **Comparison with Run 3.** Success rose from 70% to 100%, the mean reward from 7.79 to 11.00 and the mean length from 3.60 to 3.00. This is not a like-for-like comparison, because the environment changed.
- **Hypotheses (not tested).** The fixes may have helped in two ways: they removed the 89–95% ceiling, and they removed a misleading reward signal. Before, a correct placement was sometimes scored as not placed, and the policy was then pushed to grasp again, which could displace the cube. A single run cannot separate these effects. An ablation would need Run 5 repeated with each fix alone.
- **Limits of the evidence.** One training seed and 20 evaluation episodes. With 20/20 successes the 95% lower confidence bound (Wilson) is about 84%. 100/100 on new seeds would raise it to about 96%.

## Run 6: environment fixes, 8 environments → 100%

Run directory: `runs/sac_1cube_random_sixth_evaluation` · Script: `youbot_pnp/scripts/train_sac.py` · Training steps: 100,000 · Parallel environments: 8 † · Wall time: 8,584 s (about 2.4 h, 11 fps)

† The run directory is confirmed by its TensorBoard log (8,580 s from the first to the last log entry, 11 fps at the end). The number of environments is inferred from the higher fps and shorter wall time than Run 5; record the exact command if it is still available. Environment fixes, primitives, reward, affordance and the other SAC settings are as in Run 5 (4 environments), so the only intended difference is the number of parallel environments.

### Learning curve (eval on the 20 fixed tasks)

From `runs/sac_1cube_random_sixth_evaluation/evaluations.npz`.

| Steps | Success | Mean reward | Mean length |
|---:|---:|---:|---:|
| 5,000–20,000 | 0% | −3.36 → −0.45 | 5.00 |
| 25,000 | 10% | 0.94 | 4.90 |
| 30,000 | 0% | −0.03 | 5.00 |
| 35,000 | 25% | 2.90 | 4.50 |
| 40,000 | 5% | 0.39 | 4.90 |
| 45,000 | 15% | 1.86 | 4.70 |
| 50,000 | 80% | 8.90 | 3.45 |
| 55,000 | 80% | 8.93 | 3.40 |
| 60,000 | 90% | 9.96 | 3.20 |
| 65,000–95,000 | 100% | 11.00 | 3.00 |
| **100,000** | **100% (20/20)** | **11.00** | **3.00** |

Both runs reach 100% at 65k steps. Run 6 jumps from 15% to 80% between 45k and 50k, while Run 5 climbs more gradually.

### Final evaluation (100k steps)

| Metric | Value |
|---|---:|
| `eval/success_rate` | **100%** (20/20) |
| `eval/mean_reward` | 11.00 ± 0.00 |
| `eval/mean_ep_length` | 3.00 ± 0.00 |
| `primitives/aff` | 0.998 |
| `primitives/success_grasp` | 1.000 |
| `primitives/success_reach` | 1.000 |
| `primitives/success_open` | 1.000 |
| `primitives/failure_rate` | 0 |
| `primitives/chosen_grasp` | 0.357 |
| `primitives/chosen_reach` | 0.321 |
| `primitives/chosen_open` | 0.321 |
| `train/ent_coef` | 0.0078 |
| `train/actor_loss` | −10.4 |
| `train/critic_loss` | 0.0113 |
| `train/learning_rate` | 0.0003 |
| `train/n_updates` | 94,992 |

> **Note.** As in Run 5, the `primitives/chosen_*` values cannot come from the 20 evaluation episodes: those have 60 primitive steps, and 0.357 and 0.321 are not multiples of 1/60. They are consistent with a window of recent steps (0.357 = 10/28, 0.321 = 9/28).

### Last training log (99,944 steps)

SB3 prints the episode reward rounded, so the exact value is not known. Only one log block was recorded for this run.

| Metric | Value |
|---|---:|
| `rollout/success_rate` | 100% |
| `rollout/ep_rew_mean` | 11 |
| `rollout/ep_len_mean` | 3 |
| `primitives/aff` | 0.997 |
| `primitives/failure_rate` | 0 |
| `primitives/chosen_grasp / reach / open` | 0.321 / 0.357 / 0.321 |
| `train/ent_coef` | 0.00781 |
| `train/critic_loss` | 0.0135 |
| `train/n_updates` | 94,936 |
| `time/episodes` | 26,700 |
| `time/fps` | 11 |
| `time/time_elapsed` | 8,584 s |

## Effect of the number of parallel environments

The same progression was run with 4 and with 8 parallel environments (`SubprocVecEnv`), with the same number of primitive steps (100k) and, as far as is known, the same number of gradient updates (1 per transition, about 95k updates in both).

| Stage | 4 environments | 8 environments |
|---|---:|---:|
| Initial setup (before any change) | 0% | 0% |
| After changing the affordance score ‡ | 70% | 55% |
| After the environment fixes | **100%** (20/20) | **100%** (20/20) |
| Wall time for 100k steps (after the fixes) | 12,233 s (8 fps) | 8,584 s (11 fps) |

‡ **TODO: clarify what changed between the 0% runs and the 55% / 70% runs.** Run 2 above attributes the jump from 0% to 55% to the potential-based reward, while this table follows the description that the affordance score was changed. If both changed, say so here and in Run 2 so that the improvement is not attributed to a single cause. Also record the directory of the second 0% run (only `runs/sac_1cube_random_s0_1117_1910` is listed in Run 1) and the number of environments of Runs 1–3. In the table above, Run 2 (55%) is taken as the 8-environment run and Run 3 (70%) as the 4-environment run.

Observations:

- **With the fixed environment the number of environments does not change the final result.** Both runs reach 100% (20/20) with a mean reward of 11.00 and episodes of exactly 3 steps. 8 environments are faster: the wall time falls by about 30% (from 12,233 s to 8,584 s), which is consistent with more parallel simulation, although the machine load may also have played a part.
- **The 70% vs 55% gap before the fixes is not conclusive.** It is 14/20 against 11/20 evaluation episodes, with one training seed per setting. The 95% (Wilson) intervals overlap (about 48–85% and 34–74%), so these runs do not show that 4 environments were better.
- **The final entropy coefficient is lower with 8 environments** (0.0078 against 0.0141 with 4). This is only an observation; its effect has not been tested.

## Comparison of the main runs

| Metric | Run 1: state-based | Run 2: potential-based | Run 3: original primitives | Run 5: fixed env, 4 envs | Run 6: fixed env, 8 envs |
|---|---:|---:|---:|---:|---:|
| Environment | original | original | original | fixed | fixed |
| Parallel environments § | 4 and 8 | 8 | 4 | 4 | 8 |
| Training steps | 100k | 100k | 100k | 100k | 100k |
| Evaluation success | 0% | 55% | 70% | **100%** (20/20) | **100%** (20/20) |
| Mean evaluation reward | 5.13 | 6.0 | 7.79 | **11.00** | **11.00** |
| Mean episode length | 5.0 | 3.9 | 3.60 | **3.00** | **3.00** |
| Wall time | not recorded | not recorded | 10,893 s | 12,233 s | 8,584 s |
| Main observation | Reward hacking | Learned grasp → reach → open | Better, below target | Ceiling of the environment removed | Same result, about 30% faster |

§ The environment counts of Runs 1–3 come from the description of the 4-environment and 8-environment results (see the TODO above); confirm them. Run 1 appears with both counts because the initial 0% was obtained with 4 and with 8 environments, but only one of those runs is documented above.

Run 4 (extended primitives, 35%) is documented in the follow-up investigation above. Runs 1–3 used the original environment, so comparing them with Runs 5 and 6 is only indicative.

## Four cubes with fixed goals (Runs 7–11)

Status: the oracle solves the task, but no learned policy has solved it yet. All five runs ended at 0% evaluation success. Runs 7 and 8 never chose `reach`; Runs 9–11 chose it again in training, but not reliably enough to place all four cubes.

### Goal and design of the `fixed_goals` variant

The target use is 4 cubes that start in diverse positions and always end in the same place. Each cube has its own fixed destination, and the policy has to place it there wherever it starts. The existing `random` variant does not do this: it also shuffles the goals in every episode (they go to the free slots at random). `fixed_goals` is therefore the variant that matches the target use, and it is the only one used for now.

| Cube | Fixed goal (x, y) |
|---|---|
| red | (0.86, 0.44) |
| green | (0.86, 0.26) |
| blue | (0.86, 0.38) |
| yellow | (0.86, 0.32) |

These are the nominal goals of `main.py` (`NOMINAL_GOAL_SLOTS`), so the results can be compared with the FSM. The start positions are a **random permutation of the four far-row slots** (x = 0.93, y = 0.26, 0.32, 0.38, 0.44), so any colour can start in any corner (24 arrangements), plus the usual ±1 cm jitter (x clamped to ≤ 0.93) and a random yaw.

Design decisions and limits:

- **Starts only in the far row.** The near row holds the goals. A cube that started on another cube's goal would block it, and solving that needs the `occupied` / `swap` behaviour (moving a cube to a free buffer slot first), which is a separate step.
- **Limited diversity.** The start positions are the four slots that were checked for reachability and have 6 cm spacing, so the diversity is the 24 arrangements plus jitter and yaw, not arbitrary positions on the table.
- **`random` (goals also vary) is not used for now.** It could be tested later as a generalisation test: the policy would have to read the goal from the observation instead of learning it per colour.

Code: `fixed_goals` is added to `VARIANTS`, and `generate_task` has a branch that takes `goal_slots = NOMINAL_GOAL_SLOTS[:n]` and `start_slots = rng.permutation(_free_slots(goal_slots))[:n]`.

### Oracle check

| Primitives | Tasks | Solved |
|---|---|---:|
| Local machine † | seeds 0–99 | 100/100 |
| Local machine † | evaluation seeds 10000–10019 | 20/20 |
| Separate copy, with the vertical rise ‡ | seeds 0–59 | 60/60 |
| Separate copy, with the vertical rise ‡ | evaluation seeds 10000–10019 | 20/20 |
| Separate copy, without the vertical rise ‡ | seeds 0–39 | 40/40 |

† Confirm which primitives were active in that run. ‡ Measured on a separate copy of the repo (MuJoCo 4.0.1, Python 3.12).

### Runs 7 and 8

Run directories: Run 7 is `runs/sac_4cube_fixed_goals_trial` (100k steps), Run 8 is `runs/sac_4cube_fixed_goals_s0` (500k steps). Parallel environments and commands: *to be recorded*.

| | Run 7: generator only | Run 8: generator + primitive fix |
|---|---:|---:|
| Training steps | 100k | 500k |
| Wall time | 6,786 s (1.9 h, 14 fps) | 26,079 s (7.2 h, 19 fps) |
| Evaluation success | 0% | 0% |
| Mean evaluation reward | −2.88 ± 2.64 | −0.06 ± 0.09 |
| Mean episode length | 20 (the limit) | 20 (the limit) |
| `chosen_grasp / reach / open` (eval log) | 0.563 / 0 / 0.437 | 0.5 / 0 / 0.5 |
| `success_grasp` | 0.794 (training: 0.64–0.73) | 1.0 |
| `success_open` | 1.0 | 1.0 |
| `failure_rate` | 0.116 (training: 0.16–0.22) | 0 |
| `primitives/aff` | 0.947 | 0.996 |
| Training `rollout/ep_rew_mean` | −1.44 | −0.055 |
| `train/ent_coef` | 0.0023 | 0.0006 |
| `train/n_updates` | 94,992 | 494,992 |

For comparison, the 1-cube runs with 100% success ended with `ent_coef` 0.0141 (4 environments) and 0.0078 (8 environments) at 100k steps.

What the logs show:

- **`reach` is never chosen** in either run, and the policy runs `grasp` and `open` until the 20 steps are used up. In Run 8 that means 10 grasps and 10 opens per episode. A grasp raises the potential (the cube is held) and the following open lowers it again, so the net reward is about zero (−0.055 per episode).
- **The primitive fix worked.** With it, `success_grasp` went from 0.64–0.79 to 1.0 and `failure_rate` from 0.12–0.22 to 0. The two runs also differ in length (100k against 500k steps), so the comparison is not isolated.
- **Exploration has stopped.** `ent_coef` fell to 0.0006 in Run 8, about 20 times below the value of the 1-cube runs.

### Why `reach` is not learned

The per-attempt incentive to try `reach` is the same as in the 1-cube setting that did learn. It was computed with the repo's own affordance and potential formulas, for 400 seeds and 400 random reach targets per cube, assuming that the target is uniform in the action space and that the held cube is at its start position. It is a model, not a run of the simulator.

| | 1 cube, `random` | 4 cubes, `fixed_goals` |
|---|---:|---:|
| Start → goal distance (mean, range) | 10.6 cm (5.1–20.1) | 11.0 cm (6.0–20.2) |
| P(random reach within 1 cm of the goal) | 0.24% | 0.25% |
| Mean affordance of a random reach | 0.32 | 0.31 |
| Mean shaping reward | +0.016 | +0.024 |
| Mean affordance penalty | −0.681 | −0.688 |
| **Mean reward of a random reach** | **−0.664** | **−0.664** |

A random reach costs about −0.66 (almost all of it the affordance penalty), against about −0.05 for the grasp/open loop. The cost is the same as with 1 cube, so it does not explain the difference by itself.

**Hypothesis (not tested):** what changes is the payoff of the first lucky placement. With 1 cube it is worth about +11 (+1 for the placement and +10 at the end). With 4 cubes it is worth about +1, because the +10 is only paid when all four cubes are placed. The signal that could make `reach` attractive is about 11 times weaker against the same cost, and the entropy coefficient decays before a lucky reach is found often enough. Even with 1 cube, success needed tens of thousands of steps to appear (Run 2: none for 35k steps).

### The primitive fix: why `primitives.py` changes

After `open`, one finger still touches the cube that has just been placed. The next primitive calls `_free_start`, which treated that contact as a collision and moved the arm with `servo_to`, a straight line in joint space that does not check collisions and does not ignore the cube. With 1 cube the episode ends right after the placement, so this never mattered. With 4 cubes the arm keeps working next to the cubes that are already placed, and in the tests the finger moved a placed cube by about 20 mm, out of reach and out of tolerance.

The fix replaces that movement (and the one in `_lift`) with `_rise`, a vertical rise of the TCP by `APPROACH_HEIGHT` in five IK waypoints, so the finger slides up along the cube. Nothing else changes in `grasp`, `reach` or `open`, and the policy interface is the same.

A correction to an earlier statement: the rise is **not** required for the oracle in `fixed_goals` (40/40 without it). The claim that it was necessary came from the `random` variant (53/60 without, 60/60 with). It matters for the sequences that a learning policy produces and the oracle never does (opening without a reach, grasping again), which is consistent with the change in `success_grasp` from Run 7 to Run 8. It stays in.

### Run 9: reach snap

Run directory: `runs/run9_reach_snap` · Script: `train_sac.py` (SB3 SAC) · 100k steps · Wall time 5,913 s (1.6 h, 16–18 fps) · Code: commit `d2ed2b2`

#### Design

`reach` is made to snap onto the goal of the held cube when the target is within 3 cm of it in xy, in the same way `grasp` already snaps onto the nearest unplaced cube. The policy then only has to aim near the goal. By the area of the 3 cm circle over the action space, the chance that a random reach counts as a hit rises from 0.25% to about 6.8%.

| File | Change |
|---|---|
| `rl/primitives.py` | `REACH_SNAP = 0.03`; `Primitive` takes `goal_of`; at the start of `Reach._run`, if a cube is held and the target is within `REACH_SNAP` (xy) of its goal, the target becomes the goal |
| `rl/env.py` | the three primitives receive `goal_of=lambda c: self.cfg.goals[c]`; `_affordance` uses `tol=0.03` for `reach` |
| `rl/affordance.py` | `reach` is measured in xy (`n = 2`), because the snap fixes z |

Test on a separate copy (4 cubes, `fixed_goals`, seeds 10000–10005, one cube per seed):

| Reach aimed at | Cube placed | Mean final error |
|---|---:|---:|
| 0 to 2.8 cm from the goal | 6/6 (every offset tested) | 1.0 mm |
| 4.5 cm from the goal (outside the snap) | 0/6 | 43.4 mm |

The oracle still solves 8/8 tasks.

Design implication: the policy no longer learns fine placement, only which goal to go to. With fixed goals this is what is wanted, but it is a design decision and should be reported as such. `PLACE_TOL` is not changed.

Protocol: a 100k-step screening run, not 500k. Criterion: if `chosen_reach` is still 0 at 100k steps, stop.

#### Result

Values from the TensorBoard log, averaged over each 10k-step window. `chosen_reach` and `success_grasp` come from the training rollouts.

| Steps | `chosen_reach` | `success_grasp` | Eval mean reward |
|---:|---:|---:|---:|
| 0–10k | 0.295 | 0.11 | −12.96 |
| 10–20k | 0.038 | 0.48 | −3.54 |
| 20–60k | 0.002–0.009 | 0.61–0.63 | −3.75 to −2.79 |
| 60–90k | 0.012–0.027 | 0.61 | −3.55 to −3.09 |
| 90–100k | 0.070 | 0.63 | −3.90 |

| Final metric (100k) | Value |
|---|---:|
| Evaluation success | **0%** |
| Mean evaluation reward | −4.48 ± 2.47 |
| Mean episode length | 20 (the limit) |
| Training `rollout/success_rate` | 0% throughout |
| `train/ent_coef` | 0.0028 |

- **The stop criterion was not met, but only barely.** `chosen_reach` collapsed to almost 0 by 20k steps, as in Runs 7 and 8, and recovered slowly from about 60k on (0.125 in the last log entry). No training or evaluation episode was solved.
- **Grasp success stayed at about 0.6**, against 1.0 at the end of Run 8 with the same primitive fix. Run 7 (100k steps, without the fix) ended at 0.79. The 1.0 in Run 8 is therefore more likely a result of the longer training (500k steps) than of the primitive fix alone. A failed grasp here means the policy aimed more than 2 cm away from every unplaced cube, which is a property of the policy, not of the primitive.
- The entropy coefficient fell to the same level as in Run 7 (0.0028 against 0.0023), so the snap did not change how fast exploration stopped.

### Run 10: curriculum

Run directory: `runs/run10_curriculum` · Script: `train_sac.py --curriculum` (SB3 SAC, reach snap as in Run 9) · 100k steps · Wall time 5,838 s (1.6 h, 17–19 fps) · Code: commit `88e5940`

#### Design

With `--curriculum`, each **training** episode draws k uniformly from 1 to 4. Only k cubes start in the far row; the other 4 − k start on their own goal and already count as placed. An episode with k = 1 is the 1-cube task that SAC solved in Runs 5 and 6, and it pays the +10 for "all placed" after a single placement. The evaluation environment does not use the curriculum: it always starts with all four cubes to place, on the same 20 fixed tasks as before.

This is a simpler version of the 1 → 2 → 4 curriculum proposed earlier. Because the number of cubes in the scene stays at 4, the observation size does not change and no fixed-size observation was needed.

#### Result

| Steps | `chosen_reach` | Training success | `success_grasp` | Eval mean reward |
|---:|---:|---:|---:|---:|
| 0–10k | 0.303 | 0.004 | 0.08 | −12.14 |
| 10–20k | 0.036 | 0.004 | 0.32 | −2.83 |
| 20–70k | 0.011–0.058 | 0–0.002 | 0.48–0.53 | −3.36 to −2.70 |
| 70–80k | 0.107 | 0 | 0.50 | −2.66 |
| 80–90k | 0.113 | 0.024 | 0.52 | −2.63 |
| 90–100k | 0.155 | 0.060 | 0.50 | −3.85 |

| Final metric (100k) | Value |
|---|---:|
| Evaluation success | **0%** |
| Mean evaluation reward | −5.08 ± 3.38 |
| Mean episode length | 20 (the limit) |
| Last training log: `chosen_reach` | 0.462 |
| Last training log: `rollout/success_rate` | 11% (`ep_len_mean` 18.95) |
| `train/ent_coef` | 0.0098 |

- **This is the only run with a clear upward trend.** From 70k steps on, `chosen_reach` rises steadily (0.46 in the last log entry), the first training episodes are solved, and the mean training episode becomes shorter than 20 steps for the first time.
- **The training success comes from the easier episodes.** The log does not record k per episode, but a quarter of the training episodes have k = 1. 11% success is consistent with the policy solving part of the 1-cube episodes and none of the 4-cube ones. This is a hypothesis; logging success per k would confirm it.
- **The entropy coefficient stayed higher** (0.0098 against 0.0028 in Run 9), close to the level of the successful 1-cube runs (0.0078–0.0141).
- **The evaluation does not show it yet.** The last evaluation (−5.08) is the worst after 15k steps, and the critic loss rose from about 0.1 to 0.84 at the end, so the policy was still changing when the run stopped.

### Run 11: MAPLE-style hybrid SAC (plan step 6)

Run directory: `runs/run11_hybrid` (with `config.json`) · Script: `train_hybrid.py` · 100k steps, 4 environments, curriculum on, seed 0 · Wall time 21,430 s (6.0 h; fps fell from about 18 at the start to 4.7 at the end) · Code: commit `279213b`

#### Design

`youbot_pnp/rl/hybrid_sac.py` ports MAPLE's `PAMDPPolicy` / `SACHybridTrainer`. Instead of one 7-dimensional Gaussian whose argmax over the first three values picks the primitive (Runs 1–10), the policy has two parts:

- a **task policy**: a categorical distribution over `grasp`, `reach`, `open`;
- a **parameter policy**: one tanh-Gaussian head with (x, y, z, yaw) per primitive.

Each part has its own entropy temperature with its own target (`alpha_s`, `alpha_p`). The target entropy of the primitive choice is held high (0.97 · ln 3) for the first 50k steps (`high_ent_steps`) and then lowered to 0.5 · ln 3 (`one_hot_factor`). This is the structural fix proposed for the collapse of the primitive choice in Runs 7–9: the choice can no longer become deterministic before the parameters have been learned. The environment, reward, reach snap and curriculum are the same as in Run 10.

#### Result

| Steps | `chosen_reach` | Training success | `success_grasp` | Eval mean reward |
|---:|---:|---:|---:|---:|
| 0–10k | 0.304 | 0.004 | 0.09 | −8.00 |
| 10–50k | 0.274–0.283 | 0–0.006 | 0.29–0.43 | −3.77 to −2.59 |
| 50–60k | 0.137 | 0 | 0.48 | −3.30 |
| 60–90k | 0.095–0.106 | 0 | 0.52–0.59 | −3.15 to −2.82 |
| 90–100k | 0.138 | 0.006 | 0.51 | −2.89 |

| Final metric (100k) | Value |
|---|---:|
| Evaluation success | **0%** |
| Mean evaluation reward | −3.44 ± 2.47 (best: −1.92 at 35k) |
| Mean episode length | 20 (the limit) |
| Last training log: `rollout/success_rate` | 2% |
| Primitive-choice entropy `entropy_s` | 0.549 (= its target, 0.5 · ln 3) |
| Task-policy probabilities in the training batch (`pi_grasp / reach / open`) | 0.64 / 0.12 / 0.25 |
| `alpha_p` (parameter temperature) | 0.0044 |

- **The separate entropy works as intended.** `chosen_reach` stayed at about 0.28 for the first 50k steps instead of collapsing within 20k as in Runs 7–10, and the primitive entropy follows its target exactly.
- **It was not enough.** As soon as the target was lowered at 50k, `chosen_reach` fell to about 0.1, and no evaluation episode was solved. Keeping `reach` in the mix did not by itself make the policy learn *where* to reach.
- **The Q-values were unstable.** The mean predicted Q rose to 59–72 between about 29k and 53k steps and fell back to 0.12 at the end, while real returns stayed negative. This looks like a phase of value overestimation and should be checked before the next hybrid run.
- **The run was slow.** At 6.0 h it took more than three times as long as Run 10 for the same number of steps. Whether the drop to 4.7 fps comes from the trainer or from machine load is not known.

#### Diagnosis after the run

Two checks on the saved checkpoints, run after training (diagnostic scripts, not part of the repo).

**1. What the final policy does.** `final.pt`, deterministic, evaluation seeds 10001–10004. Every episode is the same 20-step loop:

```
held=None        pi=[0.84 0.07 0.09] -> grasp   r=+0.27
held=cube_green  pi=[0.04 0.24 0.72] -> open    r=-0.27   (reach head aims 5.1 cm from the goal)
... 10 times ... return ≈ 0
```

Grasps always succeed. With a cube held, the task policy picks `open` with p = 0.72–0.81 and `reach` with only 0.14–0.24, and the reach head aims 5–8 cm from the goal, outside the 3 cm snap.

**2. What the critic believes.** 12 states with one cube held (evaluation seeds 10000–10011, one grasp each by hand), min of the two Q networks:

| Checkpoint | Reach head → goal | Q(open) | Q(reach @ head) | Q(reach @ exact goal) | States with Q(goal) > Q(open) |
|---|---:|---:|---:|---:|---:|
| 25k | 13.0 cm | +59.0 | +58.5 | +57.7 | 0/12 |
| 50k | 10.4 cm | +83.9 | +83.4 | +82.5 | 0/12 |
| 75k | 9.5 cm | +19.2 | +18.7 | +17.4 | 0/12 |
| final | 5.1 cm | +0.66 | +0.42 | **−0.15** | 1/12 |

- **The critic rates the correct action lowest.** Reaching onto the exact goal, which snaps and lets the next `open` place the cube, is valued below both `open` and the reach head's own target. The actor follows the critic's gradient, so nothing pulls the reach head into the snap zone. The head moved from 13 to 5 cm only along the slope of the affordance penalty.
- **Why the critic never learned it.**
  1. **The entropy bonus swamped the targets for the first 50k steps.** With the primitive-entropy target at 0.97 · ln 3, close to the maximum, `alpha_s` rose to 1.5. Each step's soft-Q target then contains about `alpha_s · H_s` ≈ 1.6 of entropy bonus, which bootstrapping through time-limit truncations accumulates toward 1.6 / (1 − 0.99) ≈ 160. The task differences between primitives are below 1, under 1% of the regression target. This is the overestimation phase noted above.
  2. **The targets then moved.** When `alpha_s` fell to 0.35 at 50k, Q drained from 84 to 0.7 over the remaining 50k steps.
  3. **Parameter exploration collapsed.** After 50k, `alpha_p` fell to 0.004 (`entropy_p` = −4), so reach targets became a narrow distribution 5–10 cm from the goal, and new "snap → open → placed" transitions practically stopped.
  4. **The loop is a safe local optimum.** Grasp + open nets about 0; a missed reach costs λ(1 − aff) ≈ −0.2 to −0.5, and the next `open` undoes its shaping gain.
- **Correction to point 2 of the summary below.** About 25% of the training episodes had k = 1, which pays the +10 after a single placement, and training success was still 0–2%. The run failed at single placements, not only at the long horizon. Runs 12 and 13 test this on the 1-cube task.

### Summary of Runs 7–11

| Run | Change (cumulative from Run 9 on) | Steps | Eval success | `chosen_reach` at the end of training | Training success at the end |
|---|---|---:|---:|---:|---:|
| 7 | baseline SAC, `fixed_goals` | 100k | 0% | 0 | 0% |
| 8 | + primitive fix (vertical rise) | 500k | 0% | 0 | 0% |
| 9 | + reach snap | 100k | 0% | 0.07 (0.125 last log) | 0% |
| 10 | + curriculum (training only) | 100k | 0% | 0.16 (0.46 last log) | 6% (11% last log) |
| 11 | + MAPLE hybrid policy and trainer | 100k | 0% | 0.14 | 0.6% (2% last log) |

"At the end of training" is the mean over the last 10k steps; "last log" is the final TensorBoard entry.

What the five runs show together:

1. **The primitives are not the bottleneck.** The oracle solves 100/100 tasks with the same primitives, and `success_open` is 1.0 in every run. Failed grasps (about 40–50% in Runs 9–11) and failed reaches (about 30% in Run 11) come from the targets the policy chooses, not from the primitives.
2. **The bottleneck is the long-horizon credit assignment** (for Run 11, see the correction in [its diagnosis](#diagnosis-after-the-run): the hybrid trainer also failed at single placements). A placement is worth about +1 out of a +14 episode, and the +10 is only paid after four correct `grasp → reach → open` sequences. Every change that made the signal easier to find helped a little (snap: `reach` comes back; curriculum: some episodes are solved), but none made the full task reachable within 100k steps.
3. **The curriculum is the most promising lever so far**, because it is the only one with a rising trend in training at the end of the run.

### Next experiments for 4 cubes

In this order, one change at a time:

*Updated after Run 16.* The Q-value overestimation of item 3 in the earlier list has been checked and explained (see [Hybrid SAC on one cube](#hybrid-sac-on-one-cube-runs-1215)). The order is now:

1. ~~**Make the hybrid trainer stable on 1 cube first.**~~ Done: Run 15 (no entropy term in the critic target) reached 100% at 25k.
2. ~~**4 cubes with the fixed trainer, without demonstrations.**~~ Done: Run 16 solves 42% of full 4-cube tasks with the stochastic policy, but 0% deterministically, because of grasp misses just outside the snap and repeated reaches (see [Run 16](#run-16-4-cubes-fixed-trainer-curriculum)).
3. ~~**Run 17: step count in the observation, truncation as terminal.**~~ Done: deterministic 57% on 100 tasks, reach-repeat loops mostly gone (see [Run 17](#run-17-step-count-in-the-observation)).
4. ~~**Run 18: grasp affordance matched to the snap.**~~ Done: deterministic 78% on 100 tasks. The remaining grasp misses aim between two cubes (see [Run 18](#run-18-grasp-affordance-matched-to-the-snap)).
5. **Against the averaged grasp targets** (*added after Run 18*), in order of cost:
   - **Wider grasp snap (3.5 cm)**, as an env option, retrained. The what-if test gives 90% deterministic without retraining. It hides the averaging rather than solving it.
   - ~~**Run 18's settings for 300k steps.**~~ Done (Run 19): peaks at 84% deterministic (mean over 150–200k), then declines slightly to 72% over 250–300k. Longer training alone does not remove the averaging (see [Run 19](#run-19-run-18s-settings-for-300k-steps)).
   - **Object-centric grasp:** the discrete head chooses the cube (grasp becomes 4 discrete options, plus `reach` and `open`), and the continuous parameters become an offset and yaw relative to that cube. The choice between equally good cubes then moves into the categorical policy, which can represent several modes. This matters more for `occupied` and `swap`, where the order counts. It deviates further from MAPLE's purely parametric primitives.
6. **A placement bonus** if reach repeats remain: today `open` at the goal earns only +0.25, because a held cube at its goal already has potential 0.75. After Run 18 they cause 4 of 22 deterministic failures.
7. **Oracle demonstrations in the replay buffer, RLPD-style** (now only to speed up learning: Run 16 shows that the placements can be chained without them) (Ball et al. 2023): a separate demonstration buffer filled by `check_oracle.py`'s `oracle_step` through `env.step()`, 50% of every batch drawn from it, and LayerNorm in the critic. Proposed with **single-placement demonstrations** (k = 1 episodes), so that RL still has to learn to chain the four placements. This changes the claim from "learned from scratch" to "RL from demonstrations"; a behaviour-cloning baseline on the same demonstrations is needed to show what RL adds. If it is not enough, add Nair et al.'s (2018) Q-filtered behaviour-cloning term to the actor loss.
8. **A lower affordance weight λ (0.1–0.2)** remains an option, so that a random reach costs about −0.07 to −0.13 instead of −0.66.

Why demonstrations were proposed rather than more tuning (written before Runs 14–16; Run 16 showed that with the fixed trainer the placements are chained without demonstrations, so this argument applied to the broken trainer): across Runs 7–11 (about 900k primitive steps), no 4-cube episode was solved, even in training, and the Run 11 critic rates the correct reach below `open` because it never saw it succeed. A better-tuned critic learns faster from the transitions it gets, but does not create the missing ones. The literature points the same way: Nair et al. (2018) could not solve placing 6 blocks with RL and hindsight relabelling alone, and Li et al. (2020) report that curricula fail with plain MLP policies because nothing transfers from one object to the next.

## Hybrid SAC on one cube (Runs 12–15)

Status: **solved.** With reward scale 5, a 10k-step high-entropy phase and no entropy term in the critic target (Run 15), the hybrid trainer reaches 100% evaluation success at 25k steps. Runs 12–14 each failed through a different effect of the entropy bonus in the critic target.

Purpose: Run 11 failed on 4 cubes, and its diagnosis showed it also failed at single placements. SB3 SAC solves the 1-cube `random` task (Runs 5 and 6: 100% at 65k), so running the hybrid trainer on exactly that task separates problems of the trainer from problems of the 4-cube task.

### Run 12: hybrid SAC, 1 cube, Run 11 settings

Run directory: `runs/run12_hybrid_1cube` (with `config.json`) · Script: `train_hybrid.py` · 100k steps, 4 environments, `random` variant, no curriculum, seed 0 · Wall time about 2.0 h (fps 28 at the start, 13.7 at the end) · Code: as in commit `279213b` (before the reward-scale option)

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 1 --variant random --envs 4 --steps 100000 --name run12_hybrid_1cube
```

#### Result

Means over each window of the TensorBoard log:

| Steps | Training success | `chosen_reach` | `success_grasp` | `aff` | `q_mean` | `alpha_s` | `entropy_p` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–10k | 0.1% | 0.31 | 0.04 | 0.15 | 14 | 0.75 | 2.68 |
| 10–20k | 0.3% | 0.28 | 0.38 | 0.38 | 29 | 1.08 | 1.37 |
| 20–30k | 0.1% | 0.27 | 0.54 | 0.43 | 48 | 1.44 | −0.02 |
| 30–50k | 0.05% | 0.28 | 0.56 | 0.42 | 72 | 1.55 | 0.00 |
| 50–60k | 0% | 0.16 | 0.88 | 0.75 | 68 | 0.51 | −3.19 |
| 60–90k | 0.4% | 0.13 | 0.96 | 0.86 | 27 | 0.39 | −3.99 |
| 90–100k | 7.6% | 0.25 | 0.96 | 0.91 | 12 | 0.39 | −4.00 |

| Final metric (100k) | Value |
|---|---:|
| Evaluation success | **0%** at every evaluation |
| Mean evaluation reward | 0.33 (from 55k on: 0.20–0.35) |
| Mean episode length | 5 (the limit) |
| Last training log: `rollout/success_rate` | **21%** (rising from 0–1% at 85–90k) |
| Last training log: `chosen_reach` | 0.31 |

- **It learned, but very late.** Training success rose from 0–1% at 85–90k to 3% at 93k, 10% at 97k and 21% at 100k, together with `chosen_reach` (0.16 → 0.31). The evaluation did not show it yet.
- **The parameters were learned; the primitive choice was not.** On 12 held states, the final reach head aims 2.2 cm from the goal on average (minimum 0.6 cm), inside the 3 cm snap. In the deterministic evaluation the policy grasps, then picks `open` (p ≈ 0.55–0.66) over `reach` (p ≈ 0.31–0.41), and repeats. The evaluation reward of about 0.33 is this loop.
- **The critic still does not prefer the goal.** Same check as in the Run 11 diagnosis:

| Checkpoint | Reach head → goal | Q(open) | Q(reach @ head) | Q(reach @ exact goal) |
|---|---:|---:|---:|---:|
| 25k | 15.5 cm | 46.9 | 46.7 | 45.2 |
| 50k | 13.4 cm | 82.0 | 83.7 | 82.7 |
| 75k | 8.1 cm | 24.1 | 23.7 | 23.3 |
| final | 2.2 cm | 11.23 | 11.14 | 11.01 |

- **Interpretation.**
  1. **0–50k: the entropy bonus swamped the critic**, as in Run 11 (`q_mean` up to about 80, against task differences below 1).
  2. **50–90k: Q drained** from about 80 to about 12, while the critic chased a falling target.
  3. **Remaining blocker (hypothesis, not tested): looping looks almost free to the critic.** Grasp + open nets 0 reward. The step limit is not in the observation and truncations are bootstrapped, so "open, re-grasp, reach later" costs only about 1 − 0.99² ≈ 2% of the success value of about 11, that is about 0.2. That is the same size as the Q differences above. SB3 SAC faces the same issue but had no inflated Q to hide the difference.

### Run 13: reward scale 5

Run directory: `runs/run13_hybrid_1cube_rs5` (with `config.json`) · Script: `train_hybrid.py` · **stopped at 32k** of 100k steps, 4 environments, `random`, seed 0 · Wall time 0.75 h · Code: commit `26c19d8`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 1 --variant random --envs 4 --steps 100000 \
    --reward-scale 5 --name run13_hybrid_1cube_rs5
```

#### Design

Run 12's critic could not resolve task differences against the entropy bonus. MAPLE scales the task reward by 5 in the critic target (`reward_scale=5.0` in `maple/scripts/train.py`, Table I of the paper). `HybridSAC` got a `reward_scale` argument (applied as `y = reward_scale · r + γ (1 − done) V(s')`) and `train_hybrid.py` the flags `--reward-scale` and `--tau`. Both default to the old behaviour. The logged episode rewards stay unscaled, so they are comparable with Runs 1–12. Only the reward scale differs from Run 12.

Test before the run: with the same initial networks, the critic targets for reward 1 differ by exactly 4 between scale 1 and scale 5 (q_loss 44.8 against 152.5, √(152.5/2) − √(44.8/2) ≈ 4.0). A 6k-step smoke run completed and wrote both flags to `config.json`.

#### Result

| Steps | Eval success | Eval reward | Training success | `success_grasp` | `aff` | `q_mean` | `q_loss` | `alpha_s` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5k | 0% | −5.00 | 0% | 0.04 | 0.11 | 0 | 4 | 1.0 |
| 10k | **50%** | **+5.38** | 20% | 0.84 | 0.70 | 11 | 12 | 4.0 |
| 13k | — | — | 24% | 0.76 | 0.61 | 68 | 9 | 7.0 |
| 15k | 0% | +0.15 | — | — | — | 110 | 54 | 8.8 |
| 20k | 0% | −1.80 | 0–1% | 0.36 | 0.31 | 429 | 684 | 22 |
| 25k | 0% | −3.28 | 0% | 0.14 | 0.23 | 960 | 2,160 | 34 |
| 30k | 0% | −2.54 | 0% | 0.16 | 0.25 | ~1,800 | ~5,300 | 46 |

The training columns are the TensorBoard values at the step shown; the 30k row shows the last logged values (32k).

- **The reward scale works.** 50% evaluation success at 10k, with mean episode length 4.0, is faster than any earlier run. SB3 Run 5 had 0% at 10k and 10% at 20k; Run 12 never had any. `best_model.pt` is the 10k checkpoint. Caveat: a single evaluation of 20 episodes.
- **Then the high-entropy phase destroyed it.**
  1. With a five times larger task signal, the task policy wanted to commit to the good sequence, so the primitive-choice entropy fell below its target 0.97 · ln 3 (0.83–0.87 at 7–10k).
  2. `alpha_s` rose to push it back: from 1 to 46 by 32k, with `entropy_s` pinned at 1.06.
  3. The entropy bonus in the critic target grows with `alpha_s` (about 46 × 1.06 ≈ 49 per step), so Q inflated into the thousands and the critic error (`q_loss` about 5,300) drowned the task signal.
  4. The actor's gradients became noise: grasp success fell from 0.84 to 0.16 and the affordance from 0.70 to 0.25. `alpha_p` also rose again (0.27 → 0.91), adding parameter noise.
- **Why it was stopped.** The target stays at 0.97 · ln 3 until 50k, so the runaway could not stop before then, and draining Q from thousands would have taken far longer than the 40k steps it took in Run 12.

### Run 14: high-entropy phase shortened to 10k

Run directory: `runs/run14_hybrid_1cube_rs5_he10k` (with `config.json`) · Script: `train_hybrid.py` · **stopped at 20k** of 100k steps, 4 environments, `random`, seed 0 · Wall time 0.57 h · Code: commit `26c19d8`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 1 --variant random --envs 4 --steps 100000 \
    --reward-scale 5 --high-ent-steps 10000 --name run14_hybrid_1cube_rs5_he10k
```

#### Design

As Run 13, but the forced high-entropy phase ends at 10k instead of 50k, before the `alpha_s` runaway (at 10k, `alpha_s` was still 4). Up to 10k the run is identical to Run 13 (same seed and settings, same 50% evaluation at 10k), so only the steps after 10k test the change.

#### Result

| Steps | Eval success | Eval length | Training success | Training ep. length | `q_mean` | `q_loss` | `alpha_s` | `entropy_s` | `entropy_p` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5k | 0% | 5.0 | 0% | 5.00 | 0 | 3.8 | 1.00 | — | 2.68 |
| 10k | **50%** | 4.0 | 20% | 4.82 | 11 | 11.5 | 4.01 | 0.87 | −0.02 |
| 13k | — | — | **65%** | — | — | — | — | 0.60 | — |
| 15k | 0% | 5.0 | 47% | 4.43 | 53 | 1.07 | 2.29 | 0.56 | −2.40 |
| 20k | 0% | 5.0 | **3%** | 4.97 | 57 | 0.53 | 2.08 | 0.55 | −3.80 |

- **The change did what it was meant to.** `alpha_s` fell from 4.0 to 2.1, `entropy_s` settled on its new target of 0.55, and the critic stayed stable (`q_loss` 0.5 instead of Run 13's 5,300).
- **The primitives were still executed correctly.** At 20k, grasp success was 0.97, reach success 1.00 and the affordance 0.91.
- **But the policy stopped finishing.** Training success peaked at 65% at 13–14k and fell to 3% at 20k. Training and evaluation episodes went back to the 5-step limit, while `q_mean` crept up to 57.
- **Diagnosis: the entropy bonus as a survival reward.** In the soft Bellman target, every further step adds the entropy bonus α_s·H_s + α_p·H_p. At 20k this is about 2.08 · 0.55 + 0.04 · (−3.8) ≈ 1.0 per step, in the same units as the scaled reward. Truncation at the step limit is bootstrapped (`done = 0`), so the critic never sees the episode end. A state that keeps going is therefore worth up to about 1.0 / (1 − 0.99) = 100, while placing the cube ends the episode with a value of about 5 · 11 = 55. To the critic, not finishing is worth more than succeeding, so `open` without placing, followed by a re-grasp, wins. This also explains part of the grasp → open loop of Runs 11 and 12.
- **Why it was stopped.** The bonus does not go away with more steps, and with `alpha_s` held at about 2 by its target, there was nothing that would reverse the trend.

### Run 15: no entropy term in the critic target

Run directory: `runs/run15_hybrid_1cube_nobackup` (with `config.json`) · Script: `train_hybrid.py` · **stopped at 50k** of 100k steps, 4 environments, `random`, seed 0 · Wall time 1.11 h (fps 12.3) · Code: commit `2a4ddc7` (the `backup_entropy` option; the run was started before it was committed)

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 1 --variant random --envs 4 --steps 100000 \
    --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --name run15_hybrid_1cube_nobackup
```

#### Design

One change from Run 14: `HybridSAC` got a `backup_entropy` argument (default `True`, the old behaviour) and `train_hybrid.py` the flag `--no-backup-entropy`. With the flag, the critic target is

y = 5 · r + γ (1 − done) · Σ_a π_s(a | s') · Q_targ(s', a, x_a')

without the terms −α_s log π_s − α_p log π_p. This is the `backup_entropy=False` option of RLPD (Ball et al. 2023). The entropy terms stay in the actor loss and in the temperature losses, so the policy still explores, but the value of a state no longer includes future entropy. Continuing an episode then earns nothing by itself.

Because the critic target differs from the first update at 5k on, the run already differs from Run 14 at 10k (30% instead of 50% evaluation success).

#### Result

| Steps | Eval success | Eval length | Training success | Training ep. length | `q_mean` | `q_loss` | `alpha_s` | `entropy_s` | `entropy_p` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5k | 0% | 5.00 | 0% | 5.00 | 0 | 44 | 1.00 | — | 2.68 |
| 10k | 30% | 4.40 | 13% | 4.86 | −54 | 57 | 4.09 | 0.88 | 0.31 |
| 15k | 90% | 3.65 | 68% | 4.22 | 10 | 61 | 4.42 | 0.54 | −4.00 |
| 20k | 95% | 3.10 | 87% | 3.85 | 44 | 4.4 | 3.14 | 0.55 | −4.02 |
| 25k | **100%** | **3.00** | 88% | 3.74 | 48 | 1.2 | 2.54 | 0.55 | −3.98 |
| 30k | **100%** | **3.00** | 87% | 3.69 | 49 | 0.67 | 2.40 | 0.55 | −3.98 |
| 35k | **100%** | **3.00** | 90% | 3.66 | 50 | 0.46 | 2.36 | 0.55 | −3.98 |
| 40k | **100%** | **3.00** | 85% | 3.83 | 50 | 0.33 | 2.28 | 0.55 | −3.98 |
| 45k | **100%** | **3.00** | 82% | 3.83 | 50 | 0.25 | 2.23 | 0.55 | −3.98 |
| 50k | **100%** | **3.00** | 83% | 3.82 | 50 | 0.20 | 2.18 | 0.55 | −3.98 |

At 50k: grasp success 0.95, reach success 0.99, affordance 0.95. `best_model.pt` is the 25k checkpoint. Checkpoints `hybrid_25000_steps.pt` and `hybrid_50000_steps.pt` exist; there is no `final.pt` because the run was stopped.

- **The task is solved.** Evaluation success is 100% (20/20) at all six evaluations from 25k to 50k, with mean episode length 3.00: grasp, reach, open, the shortest possible solution. SB3 SAC (Runs 5 and 6) needed 65k steps for 100%, so the hybrid trainer was about 2.6 times faster in this run.
- **The survival-bonus diagnosis is confirmed.** The only change from Run 14 is the critic target. Run 14 lost its successes after 13k; Run 15 kept them.
- **The critic is healthy.** `q_mean` levels off at about 50, which matches the scaled value of a successful episode (5 × about 10). It was still rising by about 0.1 per 5k steps at the end, by a smaller amount each time, unlike Run 14's creep. `q_loss` falls steadily, from 61 at 15k to 0.20 at 50k.
- **Training success stays below 100% on purpose.** The primitive choice is sampled during training, and `entropy_s` is held at its target 0.5 · ln 3 ≈ 0.55, so about 15% of training choices remain exploratory. The deterministic evaluation policy is the one that counts.
- **Caveats.** One seed and 20 evaluation episodes (95% lower confidence bound about 84%). The best checkpoint has not yet been evaluated on more seeds.

### What Runs 12–15 show together

| Run | Reward scale | High-entropy phase | Entropy in critic target | Eval success | What went wrong |
|---|---:|---:|---|---|---|
| SB3 Run 5 (flat SAC) | 1 | — | yes (one α) | 100% at 65k | — |
| 12 | 1 | 0–50k | yes | 0% (training: 21% at 100k) | Task signal too weak against the entropy bonus; learning starts only at about 95k |
| 13 | 5 | 0–50k | yes | 50% at 10k, then 0% | `alpha_s` runaway in the high-entropy phase, critic diverges |
| 14 | 5 | 0–10k | yes | 50% at 10k, then 0% | Entropy bonus acts as a survival reward; the policy stops finishing |
| 15 | 5 | 0–10k | **no** | **100% from 25k to 50k** | — |

![Evaluation success on the 20 fixed 1-cube tasks for Runs 5, 12, 14 and 15](docs/figures/learning_curve_1cube.png)

Runs 14 and 15 differ only in the entropy term in the critic target, so that pair isolates its effect. Run 12 differs from Run 15 in all three settings of the table. Run 14 was stopped at 20k steps and Run 15 at 50k.

1. **The hybrid structure can learn the task, and faster than flat SAC.** Run 15 reached 100% at 25k against SB3's 65k.
2. **The common cause of the three failures was the entropy bonus in the critic target.** With a weak task reward it hid the task signal (Run 12). In a long high-entropy phase it drove `alpha_s` and Q into divergence (Run 13). With a stable `alpha_s`, it still paid the policy for not ending the episode (Run 14). MAPLE keeps the term, but trains about 20 times longer with a slower critic (lr 3e-5, τ 1e-3, batch 1024, about ⅓ gradient step per sample). Why it is not affected there in the same way has not been checked.
3. **Flat SAC was less affected** because its single entropy coefficient decays freely, so the bonus shrinks to a small fraction of the task reward.
4. **All three changes from Run 12 are in Run 15** (reward scale 5, high-entropy phase 10k, no entropy backup). Which of the first two are still needed without the entropy backup has not been tested.
5. Run 13 at 10k was already the fastest early learning of Runs 1–13, and Run 12's reach head learned the goal (2.2 cm) even while its primitive choice was still wrong. Both pointed to the trainer, not the policy structure, as the problem.

Still open for the 1-cube trainer: evaluate `best_model.pt` on 100 unseen seeds, and repeat Run 15 with `--seed 1` and `--seed 2`.

### Differences between this port and MAPLE

From `maple/scripts/train.py`, `maple/launchers/robosuite_launcher.py` and Table I of the paper.

| | MAPLE | `hybrid_sac.py` (Runs 11–16) |
|---|---|---|
| Task policy / parameter policy, separate temperatures | yes | yes |
| Entropy targets | 0.97 · ln k, then 0.5 · ln k; 0, then −dim | identical |
| High-entropy phase | first 600k environment steps (200 epochs of 3,000) | first 50k primitive steps (Runs 14–16: 10k) |
| Reward scale | 5 | 1 (Runs 11–12), 5 (Runs 13–16) |
| Entropy term in the critic target | yes | yes (Runs 11–14), no (Runs 15–16) |
| Task reward | dense robosuite stage reward at every atomic step | potential difference per primitive (about ±0.3), +10 when all are placed |
| Affordance | added as a bonus, λ = 3, reach τ = 0.06 m, no snap | penalty −λ(1 − aff), λ = 1, reach τ = 0.03 m, 3 cm snap |
| lr / τ / batch / updates per sample | 3e-5 / 1e-3 / 1024 / about ⅓ | 3e-4 / 5e-3 / 256 / 1 |
| Primitives | include an atomic primitive | grasp, reach, open |

The affordance is kept as a penalty on purpose. A positive per-step bonus combined with bootstrapped truncations would make ending an episode (that is, succeeding) less attractive (the same effect that the entropy bonus had in Run 14), and a 6 cm reach radius would give full affordance at the 5 cm where Run 11's reach head stopped, removing the gradient into the 3 cm snap zone.

## Four cubes with the fixed hybrid trainer (Runs 16–19)

### Run 16: 4 cubes, fixed trainer, curriculum

Run directory: `runs/run16_hybrid_4cube_nobackup_curr` (with `config.json`) · Script: `train_hybrid.py` · 150k steps, 4 environments, `fixed_goals`, curriculum, seed 0 · Wall time 3.21 h (fps about 11–13) · Code: commit `2a4ddc7`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant fixed_goals --curriculum --envs 4 \
    --steps 150000 --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy \
    --name run16_hybrid_4cube_nobackup_curr
```

#### Design

Run 15's settings on the 4-cube task, with the curriculum of Run 10: every training episode starts with k = 1–4 cubes still to move (uniform), the rest already on their goals, always with the full 20-step limit. Run 11 had the entropy bonus in its critic target, so its 0% did not show whether the task or the trainer was the problem. This run is the from-scratch baseline with the fixed trainer.

#### Result

| Steps | Training success | Training ep. length | Eval success (deterministic) | Eval reward | `q_mean` | `q_loss` | `alpha_s` | `success_grasp` | `aff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 12% | 18.6 | 0% | −3.44 | −58 | 49 | 3.2 | 0.19 | 0.54 |
| 30k | 20% | 17.8 | 0% | −3.06 | −10 | 75 | 2.6 | 0.25 | 0.70 |
| 50k | 9% | 19.2 | 0% | −2.56 | 9 | 50 | 2.8 | 0.27 | 0.75 |
| 70k | 32% | 17.0 | 0% | −1.12 | 18 | 51 | 3.0 | 0.43 | 0.84 |
| 90k | 51% | 16.0 | 0% | −2.97 | 25 | 51 | 3.1 | 0.55 | 0.88 |
| 110k | 63% | 14.5 | 0% | −3.19 | 33 | 38 | 3.0 | 0.51 | 0.82 |
| 130k | 65% | 14.4 | 0% | −1.88 | 37 | 33 | 2.9 | 0.43 | 0.81 |
| 150k | **74%** | 13.1 | **0%** | −2.12 | 40 | 29 | 2.8 | 0.55 | 0.87 |

The training columns are the TensorBoard values at the nearest logged step (11k, 31k, …). All 30 deterministic evaluations were 0% with episode length 20. `best_model.pt` was therefore chosen by evaluation reward alone and is not necessarily the best policy.

- **Training learned steadily.** Training success rose from 12% to 74%, episodes shortened from 18.6 to 13.1 steps, and the critic stayed stable: `q_mean` rose smoothly to 40, `q_loss` fell from 75 to 29, and `alpha_s` held at about 3 without a runaway.
- **The two success rates measure different things.** Training episodes are curriculum tasks (on average 2.5 cubes to move) run with the stochastic policy. Evaluation uses full 4-cube tasks and the deterministic policy.

#### Why the evaluation shows 0%: the deterministic policy loops

`final.pt` evaluated both ways (80 curriculum tasks, seeds 20,000–20,079, and the 20 evaluation tasks):

| Policy | k = 1 | k = 2 | k = 3 | k = 4 | 20 evaluation tasks |
|---|---:|---:|---:|---:|---|
| Deterministic (argmax π_s) | 0% | 0% | 0% | 0% | 0/20, 0.75 cubes placed per episode |
| **Stochastic** (sampled, as in training) | **100%** | 88% | 53% | 46% | **10/20**, 3.0 cubes placed per episode |

The stochastic policy chains all four placements, for example `g+ r+H r+H o+H g+ r+H r+H o+H g+ r+H o+H g+ r+H r+H o+H` (15 steps). The deterministic policy falls into loops that last until the step limit:

- `g+ r+H r+H r+H …`: the cube is held at its goal and the policy reaches to the same spot again and again.
- `g- g- g- …`: the same failing grasp, repeated.

A primitive that does not change the state produces the same observation, so the argmax repeats it. The stochastic policy leaves the loop by chance, for example when it samples `open` (π_open ≈ 0.2).

Choosing the primitive by argmax over the critic's Q instead of π_s also gave 0/20. On held-at-goal states, the critic barely separates `reach` and `open`, and sometimes ranks `reach` higher: Q(grasp, reach, open) = (24.5, 26.6, 27.3), (29.3, 37.7, 33.8), (39.3, 45.2, 41.3).

**Why looping is nearly free for the critic.**

1. Another `reach` at the goal succeeds, keeps the potential unchanged, and has affordance 1, so it is not penalised.
2. The step count is not in the observation and truncations are bootstrapped. A wasted step therefore costs only (1 − γ)·Q ≈ 0.35, below the critic's error.
3. `open` at the goal earns only +0.25 for the first three cubes: a held cube at its goal already has potential 0.75, a placed one 1.0. With 1 cube, `open` paid +10.25, which is why Run 15 had no loop.

#### Failure analysis

With `youbot_pnp/scripts/analyze_failures.py`, the stochastic `final.pt` was run on 100 full 4-cube tasks (the 20 evaluation tasks and 80 unseen ones, seeds 30,000–30,079). Every step was labelled from the state before it and its outcome.

- **42/100 solved**, 5/20 on the evaluation tasks. The earlier 10/20 shows that a single stochastic evaluation of 20 episodes varies by about ±10 percentage points.
- Successful episodes take 16.5 steps; the minimum is 12.
- All 58 failed episodes ran to the step limit. **No cube was lost.** Most came close: 26 placed 3 cubes, 16 placed 2, 12 placed 1, 4 placed none.

| Step type (failed episodes) | Per episode | Share |
|---|---:|---:|
| Useful | 7.9 | 40% |
| **Grasp misses the 2 cm snap** (aimed 2–6 cm from an unplaced cube) | **6.1** | **31%** |
| **Reach while the held cube is already at its goal** | **3.3** | **16%** |
| `open` with an empty hand | 1.3 | 6% |
| `reach` with an empty hand | 0.9 | 5% |
| Other (grasp while holding, drop off the goal, reach not ending at the goal) | 0.5 | 2% |

By the most frequent wasted step, the failed episodes split as follows:

- **35/58: grasp misses.** 25 of them contain a loop of at least 4 identical misses.
- **22/58: reach repeats.** 13 of them contain a loop of at least 4.
- 1/58: open with an empty hand.

Even successful episodes spend 2.4 steps per episode on reach repeats.

**Grasp precision.** Distance from the grasp target to the nearest unplaced cube, for grasps with an empty hand:

| | n | Median | 10th–90th percentile |
|---|---:|---:|---:|
| Successful grasps | 349 | 1.0 cm | 0.35–1.8 cm |
| Failed grasps | 383 | 2.95 cm | 2.2–5.0 cm |

**No grasp inside the snap failed**, so the primitive is reliable and every failure is a target just outside the 2 cm snap. The grasp affordance hardly penalises such a miss. With `AFF_TOL` = 5 mm and `AFF_SCALE` = 10/m, a grasp aimed 3 cm away still scores aff ≈ 0.76 (penalty −0.34 including the failure term), against 0.86 for a successful grasp at 1.9 cm. The score falls by only about 0.1 per cm.

The reach affordance, by contrast, uses the snap radius as its tolerance (`tol = REACH_SNAP`), and reach almost never ends off the goal (13 steps in 100 episodes). The parameter-entropy target of −4 also leaves about 1 cm of sampling noise per axis during training, half the snap radius.

#### Conclusions

1. **The 4-cube task is learnable from scratch with the fixed trainer.** Run 16 is the first run that solves full 4-cube tasks (42% stochastic), without demonstrations. Runs 7–11 never solved one, even in training.
2. **The remaining problem is wasted steps, not missing skills.** All primitives work, no cube is lost, and failed episodes run out of steps with 2–3 cubes placed.
3. **Two causes, in order of size:** grasp targets just outside the snap (35 of 58 failures), and repeated reaches at the goal instead of `open` (22 of 58).
4. **The deterministic evaluation turns each waste into a permanent loop**, so it reports 0% for a policy that solves 42% stochastically. `train_hybrid.py` now logs a stochastic evaluation next to the deterministic one (`eval_stochastic/`, commit `11a1e1c`). The deterministic success rate stays the main result.

### Run 17: step count in the observation

Run directory: `runs/run17_hybrid_4cube_timeobs` (with `config.json`) · Script: `train_hybrid.py` · 150k steps, 4 environments, `fixed_goals`, curriculum, seed 0 · Wall time about 3.5 h (fps 12.1) · Code: commit `df94458`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant fixed_goals --curriculum --envs 4 \
    --steps 150000 --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs \
    --name run17_hybrid_4cube_timeobs
```

#### Design

Run 16 plus `--time-obs`: the observation gets `n_steps / max_steps` (0 at reset, 1 at the step limit), and time-limit truncations are stored as terminal (`done = 1`). This is the standard treatment of a task with a real time limit (Pardo et al. 2018, "Time Limits in Reinforcement Learning"). In Run 16 the critic saw an endless task in which a wasted step costs only about 0.35. With the step count, it can learn that a wasted step can cost the +10 success bonus once time runs short, and a repeated state becomes a different observation, so the deterministic policy can leave a loop.

- **Confirmed if:** deterministic evaluation success rises above 0%, and fewer reach repeats appear in `analyze_failures.py`.
- **Refuted if:** the deterministic policy still loops at 100k.
- **Expected limit:** grasp misses remain.

#### Result

| Steps | Training success | Training ep. length | Eval success (det.) | Eval success (stoch.) | `q_mean` | `q_loss` | `alpha_s` | `success_grasp` | `aff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 3% | 19.8 | 0% | 0% | −29 | 10 | 3.1 | 0.23 | 0.44 |
| 30k | 39% | 15.6 | 0% | 0% | −3 | 53 | 2.1 | 0.29 | 0.73 |
| 50k | 48% | 14.8 | 0% | 5% | 2 | 61 | 2.3 | 0.34 | 0.75 |
| 70k | 59% | 13.7 | 5% | 20% | 9 | 65 | 2.7 | 0.37 | 0.76 |
| 90k | 68% | 12.9 | 25% | 25% | 13 | 65 | 3.0 | 0.46 | 0.80 |
| 110k | 77% | 12.3 | 45% | 40% | 17 | 64 | 3.3 | 0.46 | 0.80 |
| 130k | 84% | 11.4 | **70%** | 65% | 21 | 63 | 3.6 | 0.54 | 0.83 |
| 150k | **88%** | 11.5 | 50% | 65% | 23 | 61 | 3.7 | 0.55 | 0.80 |

Evaluations are on the 20 fixed tasks. The first deterministic success came at 55k (15%); from 80k on, every evaluation was between 25% and 70%.

- **The hypothesis is confirmed.** Deterministic evaluation went from 0% at every one of Run 16's 30 evaluations to up to 70%. Training success (88%) and episode length (11.5, curriculum tasks) are also better than Run 16 (74%, 13.1).
- **`q_mean` is lower than in Run 16 (23 against 40).** This is expected: truncations are no longer bootstrapped, so a state near the step limit has a low value.
- **The curve flattens after about 110k** (45–70% deterministic).

`analyze_failures.py` on `final.pt`, 100 full 4-cube tasks (the 20 evaluation tasks and seeds 30,000–30,079):

| | Run 16 stochastic | Run 17 stochastic | Run 17 deterministic |
|---|---:|---:|---:|
| Solved | 42% | 59% | **57%** |
| On the 20 evaluation tasks | 5/20 | 11/20 | 10/20 |
| Steps per successful episode (minimum 12) | 16.5 | 15.3 | 17.0 |
| Cubes lost | 0 | 0 | 0 |
| Grasp misses (2–6 cm) per failed episode | 6.1 | 7.1 | **13.5** |
| Reach repeats per failed episode | 3.3 | 1.5 | 1.1 |

- **The deterministic policy no longer stays in reach-repeat loops.** Only 3 of 43 deterministic failures are reach-repeat loops. Successful deterministic episodes still contain 2.9 reach repeats each, but the policy then opens.
- **Grasp misses are now the main cause.** 39 of 43 deterministic failures contain a loop of at least 4 identical grasp misses, often 10–20 in a row. The targets are again 2.2–4.8 cm from the cube (median 2.7 cm).
- **Deterministic and stochastic now solve about the same share** (57% and 59%), so the 0% of Run 16 was the reach loop, not a lack of skill.

### Run 18: grasp affordance matched to the snap

Run directory: `runs/run18_hybrid_4cube_timeobs_snapaff` (with `config.json`) · Script: `train_hybrid.py` · 150k steps, 4 environments, `fixed_goals`, curriculum, seed 0 · Wall time about 3.5 h (fps 12.0) · Code: commit `5902800`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant fixed_goals --curriculum --envs 4 \
    --steps 150000 --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs --snap-grasp-aff \
    --name run18_hybrid_4cube_timeobs_snapaff
```

#### Design

Run 17 plus `--snap-grasp-aff`: the grasp affordance is 1 inside the 2 cm snap and drops steeply outside (`tol = SNAP_TOL`, scale `GRASP_AFF_SCALE` = 50/m, instead of `AFF_TOL` = 5 mm and `AFF_SCALE` = 10/m). The reach affordance already used its snap radius as tolerance.

| Distance to the nearest unplaced cube | ≤ 2 cm | 3 cm | 4 cm | 5 cm |
|---|---:|---:|---:|---:|
| aff before (Runs 16–17) | 0.85–1.0 | 0.76 | 0.66 | 0.58 |
| aff in Run 18 | **1.0** | **0.54** | **0.24** | **0.09** |

A miss at 3 cm now costs about −0.56 instead of −0.34 (before reward scaling), and a successful grasp anywhere inside the snap is no longer penalised. Targets the grasp misses.

#### Result

| Steps | Training success | Training ep. length | Eval success (det.) | Eval success (stoch.) | `q_mean` | `q_loss` | `alpha_s` | `success_grasp` | `aff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 2% | 19.8 | 0% | 0% | −36 | 11 | 3.7 | 0.27 | 0.34 |
| 30k | 18% | 18.7 | 0% | 0% | −12 | 42 | 2.2 | 0.39 | 0.80 |
| 50k | 45% | 15.1 | 0% | 10% | −2 | 65 | 2.3 | 0.34 | 0.70 |
| 70k | 54% | 13.5 | 15% | 15% | 6 | 77 | 2.5 | 0.44 | 0.71 |
| 90k | 75% | 11.9 | 35% | 50% | 11 | 81 | 2.8 | 0.54 | 0.80 |
| 110k | 85% | 11.6 | 40% | 60% | 16 | 75 | 3.2 | 0.68 | 0.86 |
| 130k | 90% | 10.6 | 65% | 80% | 22 | 67 | 3.4 | 0.66 | 0.86 |
| 150k | 85% | 12.2 | **85%** | **80%** | 27 | 59 | 3.4 | 0.61 | 0.83 |

`aff` is not comparable with Runs 16–17, because the grasp affordance is defined differently. The last five deterministic evaluations were 75%, 65%, 55%, 60% and 85%, so the curve had not flattened at 150k. `best_model.pt` is the 150k model.

`analyze_failures.py` on `final.pt`, the same 100 tasks:

| | Run 17 det. | Run 18 stochastic | **Run 18 deterministic** |
|---|---:|---:|---:|
| Solved | 57% | 80% | **78%** |
| On the 20 evaluation tasks | 10/20 | 15/20 | **17/20** |
| Steps per successful episode (minimum 12) | 17.0 | 15.2 | **14.1** |
| Cubes lost | 0 | 0 | 0 |
| Median distance of successful grasps | 0.86 cm | 0.82 cm | 0.77 cm |
| Grasp misses (2–6 cm) per failed episode | 13.5 | 8.4 | 12.5 |
| Reach repeats per failed episode | 1.1 | 0.9 | 2.3 |

- **The best 4-cube result so far:** 78% deterministic on 100 tasks (95% confidence interval about 69–85%), and 85% at the last evaluation on the 20 fixed tasks.
- **Grasps are more precise and episodes shorter.** Successful deterministic episodes take 14.1 steps; 2 of the 12 extra steps over the minimum are reach repeats (1.8 per episode), which no longer prevent success.
- **The remaining failures are still grasp-miss loops.** Of 22 deterministic failures, 18 are loops of at least 4 identical grasp misses (median 2.9 cm from the cube), and 4 are reach-repeat loops. No grasp inside the snap failed, and no cube was lost.

#### Where the missed grasps aim

A second analysis recorded the target of every grasp with an empty hand, together with the positions of all cubes (`final.pt`, the same 100 tasks; script in the scratchpad, not in the repo). In `fixed_goals`, the four cubes always start in the row x = 0.93, in slots 6 cm apart in y (±1 cm jitter).

| Deterministic | Successful grasps (n = 350) | Near misses, 2–6 cm (n = 292) |
|---|---|---|
| Error in x (mean ± sd) | −0.1 ± 0.5 cm | −0.2 ± 0.6 cm |
| Error in y (sd) | 0.9 cm | **3.3 cm** |
| Misses where the y error is the larger one | – | **100%** |
| Distance to the nearest cube (median) | 0.8 cm | 2.9 cm |
| Distance to the midpoint of the two nearest unplaced cubes (median) | 3.0 cm | **1.1 cm** |
| Unplaced cubes at the time of the grasp | 1–4, evenly | 3 or 4 (85%), 2 (13%), **never 1** |
| Change of the target between repeated misses (median) | – | 0.08 cm |

1. **The misses are purely along the slot row.** The x error is as small as for a successful grasp.
2. **The target lies near the midpoint between two neighbouring cubes.** That is why the misses are about 3 cm from a cube: half the slot spacing.
3. **With one cube left, the policy never misses.** The error appears only when it has to choose between several cubes.
4. **No cube, slot or x position stands out**, and the sign of the y error follows the neighbouring slot (a cube at y = 0.26 is missed towards +y, one at y = 0.38 mostly towards 0.32). So it is not an offset in the observation or its normalisation.
5. **The deterministic loop is explained:** a miss does not move the robot, so the next observation differs only in `last_success` and the step count, and the mean target moves by less than a millimetre.

**Interpretation.** In `fixed_goals` any order of the cubes is equally good, so the critic's Q over the grasp position has a peak at every unplaced cube. The parameter head is a single tanh-Gaussian with one mode: when it cannot decide which cube comes next, its mean ends up between two peaks. This is a known limitation of unimodal SAC actors on multimodal Q. The stochastic policy leaves such a state only by sampling.

**What-if test, no retraining.** The same `final.pt` was evaluated with the grasp snap widened from 2 to 3.5 cm (still unambiguous, since slots are 6 cm apart and the grasp snaps to the nearest cube):

| Run 18 `final.pt`, 100 tasks | Snap 2 cm | Snap 3.5 cm |
|---|---:|---:|
| Deterministic | 78% (17/20 eval tasks) | **90%** (19/20) |
| Stochastic | 80% | 86% |

With the wider snap, 5 of the 10 remaining deterministic failures are reach-repeat loops and 4 are grasp misses.

### Run 19: Run 18's settings for 300k steps

Run directory: `runs/run19_hybrid_4cube_timeobs_snapaff_300k` (with `config.json`, log `runs/run19.log`) · Script: `train_hybrid.py` · 300k steps, 4 environments, `fixed_goals`, curriculum, seed 0 · Wall time about 7.4 h (fps 11.4) · Code: commit `5902800`

```bash
python youbot_pnp/scripts/train_hybrid.py --cubes 4 --variant fixed_goals --curriculum --envs 4 \
    --steps 300000 --reward-scale 5 --high-ent-steps 10000 --no-backup-entropy --time-obs --snap-grasp-aff \
    --name run19_hybrid_4cube_timeobs_snapaff_300k
```

#### Design

Run 18 unchanged, but twice as long. Run 18's curve was still rising at 150k, and with more training the actor might learn a tie-break between equally good cubes, which would remove the grasps aimed between two cubes (item 5 of [Next experiments for 4 cubes](#next-experiments-for-4-cubes)).

- **Confirmed if:** deterministic evaluation success keeps rising after 150k and settles above Run 18's 85%.
- **Refuted if:** it plateaus at Run 18's level.

**Not an independent seed.** Run 19 uses the same seed as Run 18, and its TensorBoard values at 10k and 30k are identical to Run 18's. The two runs diverge only from about 50k (training success 47% against 45%), because multi-process rollouts are not bit-reproducible. Run 19 is therefore a rerun of Run 18 rather than a second seed, and the first 150k of both runs show how much the result varies from that divergence alone.

#### Result

| Steps | Training success | Training ep. length | Eval success (det.) | Eval success (stoch.) | `q_mean` | `q_loss` | `alpha_s` | `success_grasp` | `aff` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 2% | 19.8 | 0% | 0% | −36 | 11 | 3.7 | 0.27 | 0.34 |
| 50k | 47% | 15.1 | 0% | 10% | −2 | 64 | 2.4 | 0.35 | 0.68 |
| 90k | 67% | 12.6 | 40% | 35% | 12 | 82 | 2.8 | 0.60 | 0.82 |
| 130k | 84% | 12.2 | 65% | 75% | 21 | 68 | 3.3 | 0.53 | 0.79 |
| 150k | 82% | 11.7 | 80% | 80% | 26 | 59 | 3.4 | 0.61 | 0.83 |
| 170k | 92% | 11.2 | 85% | 85% | 30 | 51 | 3.4 | 0.66 | 0.86 |
| 210k | 89% | 11.9 | 75% | 90% | 35 | 41 | 3.3 | 0.58 | 0.83 |
| 250k | 96% | 10.3 | 70% | 90% | 37 | 33 | 3.1 | 0.74 | 0.87 |
| 290k | 92% | 11.6 | 65% | 80% | 40 | 26 | 2.9 | 0.66 | 0.87 |
| 300k | 90% | 10.7 | **85%** | 75% | 40 | 24 | 2.8 | 0.64 | 0.83 |

Evaluations are on the 20 fixed tasks. A single evaluation varies by about ±10 percentage points, so the table is easier to read as means over blocks of 10 evaluations (every 5k steps):

| Evaluations in | 100–150k | 150–200k | 200–250k | 250–300k |
|---|---:|---:|---:|---:|
| Deterministic, mean | 60% (Run 18: 62%) | **84%** | 79% | 72% |
| Stochastic, mean | 65% (Run 18: 66%) | **88%** | 84% | 78% |

The best evaluation was 90% deterministic, at 165k (stochastic also 90%) and at 230k (stochastic 80%). `best_model.pt` is the 165k model (selection: deterministic success, then stochastic, then reward).

- **Longer training helped up to about 200k, then slightly declined.** The deterministic mean rose from 60% (100–150k) to 84% (150–200k), then fell to 72% in the last 50k. The hypothesis "keeps rising" is therefore only partly confirmed: the plateau lies at about 80–85%, about the level of Run 18's final evaluation, not above it.
- **The training metrics keep improving while the evaluation falls.** In the last 100k, training success rises to 90–96%, training episodes shorten to about 10.5 steps, `q_loss` falls from 41 to 24, and `q_mean` levels off at 40. Training uses curriculum tasks (on average 2.5 cubes to move) and the stochastic policy. The gap suggests that the policy improves on the shorter curriculum tasks rather than on full 4-cube tasks, but with one run and ±10 points per evaluation, the decline after 200k may also be noise.
- **The first 150k agree with Run 18.** Both runs average 60–62% deterministic over 100–150k. Run 18's final 85% at 150k was at the upper end of that range.
- **Deterministic episodes became shorter** (evaluation length 16–17 steps at 150–200k, 14–15 at 250–300k), so the policy wastes fewer steps when it succeeds.

`analyze_failures.py` has not yet been run on Run 19. It would show whether the grasps aimed between two cubes are still the main failure at 300k, which decides whether a longer run can replace the object-centric grasp.

### What Runs 16–19 show together

| | Run 16 | Run 17 (+ time-obs) | Run 18 (+ snap affordance) | Run 19 (Run 18, 300k) |
|---|---:|---:|---:|---:|
| Eval at 150k, deterministic (20 tasks) | 0% | 50% (best 70%) | **85%** | 80% |
| Eval at 150k, stochastic (20 tasks) | – | 65% | 80% | 80% |
| Eval at 300k, deterministic (20 tasks) | – | – | – | 85% (best 90% at 165k) |
| Mean of the last 10 evaluations, deterministic | 0% | 54% | 62% | 72% |
| `analyze_failures`, deterministic (100 tasks) | 0% | 57% | **78%** | not run |
| `analyze_failures`, stochastic (100 tasks) | 42% | 59% | 80% | not run |
| Training success at 150k (Run 19: 300k) | 74% | 88% | 85% | 82% (90%) |

1. **Each of the two changes did what it was designed for.** The step count removed the reach-repeat loops; the snap-matched affordance made grasps more precise.
2. **The remaining failure is a policy-structure problem, not a reward problem:** the unimodal parameter head averages between equally good cubes.
3. **More training alone does not get past about 85%.** Run 19 peaks at 150–200k (84% mean) and does not improve after that.
4. Runs 16–18 are single-seed runs, and Run 19 repeats Run 18's seed. The 20-task evaluation varies by about ±10 percentage points between neighbouring evaluations.

## Next steps

The 1-cube target has been reached in one run. The priority is to confirm it and record it properly before moving on.

1. **Record the runs.** Write down the directory of the second 0% run, confirm which of the environment counts belongs to each run, confirm that the environment fixes and the SAC configuration are as described, and re-run `check_oracle.py` locally (expected 100/100 and 20/20). The Run 6 directory and the learning curves of Runs 5 and 6 are now recorded.
2. **Confirm beyond 20 episodes.** Evaluate `final.zip` (and `best_model.zip`) deterministically on at least 100 seeds that were not used for training. Target: 100/100, which gives a 95% lower bound of about 96%.
3. **Repeat with other training seeds.** Train with `--seed 1` and `--seed 2` under the same configuration and report mean ± standard deviation. Keep the number of environments fixed within a comparison; 8 environments are about 30% faster.
4. **Optional ablation.** Run the oracle with each fix alone (cheap). Retrain with each fix alone only if the report needs to say which one mattered.
5. **4 cubes (`fixed_goals`).** The oracle reaches 100% (100/100 and 20/20 on the local machine †), but Runs 7–11 all ended at 0% evaluation success. The hybrid trainer is now fixed on 1 cube (Run 15: 100% at 25k, see [Hybrid SAC on one cube](#hybrid-sac-on-one-cube-runs-1215)). Run 16 (fixed trainer, curriculum, no demonstrations) solves 42% of full 4-cube tasks with the stochastic policy, but 0% deterministically, because of wasted steps that become loops. With the step count in the observation (Run 17) and a grasp affordance matched to the snap (Run 18), the deterministic policy solves 78% of 100 tasks. The remaining failures are grasps aimed between two cubes. Training twice as long (Run 19, 300k) peaks at about 84% around 150–200k and does not improve after that. Next: `analyze_failures.py` on Run 19, then a wider grasp snap or an object-centric grasp, then other seeds (seed 0 is used up: Run 19 repeats Run 18's trajectory for the first ~50k). See [Run 18](#run-18-grasp-affordance-matched-to-the-snap), [Run 19](#run-19-run-18s-settings-for-300k-steps) and [Next experiments for 4 cubes](#next-experiments-for-4-cubes). Keep `max_steps` at 20 until the failures are understood (the oracle needs 12 steps).

**What not to change:**

- **Do not raise `PLACE_TOL`.** It would make the task easier than for the FSM and break the comparison in plan step 8.
- **Do not change several reward coefficients and SAC hyperparameters at once.** It would be impossible to tell which change improved learning.
- **Do not use training reward as a substitute for task success.** The target remains the independently evaluated success rate.

## Open decisions for later steps

- **Fixed observation size.** `obs_dim = 9 · n_cubes + 7` changes with the number of cubes, so a 1-cube model cannot keep training on 2 or 4 cubes. The curriculum of Run 10 avoids this by keeping all 4 cubes in the scene and starting some on their goals. A fixed-size observation is only needed if trained models should carry over between tasks with different numbers of cubes.
- **MAPLE version (plan step 6).** Implemented in Run 11 (`hybrid_sac.py`, `train_hybrid.py`). The separate entropy keeps `reach` in the mix as intended, but did not lead to success within 100k steps. Runs 12–13 traced the Q-value overestimation to the entropy bonus in the critic target under the high-entropy schedule. With reward scale 5, a 10k high-entropy phase and no entropy term in the critic target (Run 15), it solves the 1-cube task at 25k steps, 2.6 times faster than flat SAC. This deviates from MAPLE, which keeps the entropy term, and should be stated as such. Open: whether it holds on other seeds. On 4 cubes it learns to chain the placements (Run 16: 42% stochastic, 0% deterministic). With the step count in the observation and a snap-matched grasp affordance (Run 18), the deterministic policy solves 78%, and training for 300k (Run 19) does not get past about 85%. Open: whether the grasp should become object-centric (the cube chosen by the discrete head), which is a further deviation from MAPLE.
- **Demonstrations.** If the 4-cube work uses oracle demonstrations (see [Next experiments for 4 cubes](#next-experiments-for-4-cubes)), the claim becomes "RL from demonstrations". Decide whether that is acceptable for the project before investing compute in a long from-scratch run.
- **Buffer slots for `occupied` / `swap`.** The reach affordance currently rewards only the held cube's goal. Moves to a free buffer slot need extra reach keypoints while the goal is blocked.

## Tools

| Script | Purpose |
|---|---|
| `youbot_pnp/scripts/train_sac.py` | Training with SB3 SAC (`--curriculum` for the k-cube curriculum); logs `eval/success_rate` and `primitives/*` (choice, success, aff) to TensorBoard |
| `youbot_pnp/scripts/train_hybrid.py` | Training with the MAPLE-style hybrid SAC; same logs plus `train/alpha_s`, `alpha_p`, `entropy_s`, `pi_*`; writes `config.json` |
| `youbot_pnp/scripts/watch_policy.py` | Replays a saved model in the viewer on the eval tasks and prints each primitive. Reads `time_obs` and `snap_grasp_aff` from the run's `config.json`, so it also works on Run 17 and later checkpoints |
| `youbot_pnp/scripts/check_oracle.py` | Scripted perfect policy through `env.step()`; upper bound for any learned policy and failure diagnosis (`--cubes`, `--variant`, `--seeds`, `--first-seed`) |
| `youbot_pnp/scripts/check_timing.py` | Wall time per primitive (plan step 1) |
| `youbot_pnp/scripts/analyze_failures.py` | Runs a hybrid checkpoint on the eval tasks plus unseen ones, labels every step (useful, grasp miss outside the snap, reach repeat, …), and reports why episodes fail, loops and grasp precision (`--deterministic`, `--extra-seeds`, `--cubes`, `--variant`) |
| `tensorboard --logdir runs` | Learning curves of all runs |