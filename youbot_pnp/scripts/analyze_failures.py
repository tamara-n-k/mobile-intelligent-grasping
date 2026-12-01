"""Classify every step of a trained hybrid policy and explain why its episodes fail.

    python youbot_pnp/scripts/analyze_failures.py runs/run16_hybrid_4cube_nobackup_curr/final.pt
    python youbot_pnp/scripts/analyze_failures.py <checkpoint> --cubes 1 --variant random --extra-seeds 0 --deterministic

Runs the policy on the 20 evaluation tasks plus --extra-seeds unseen ones (stochastic by default, as in training).
Each step is labelled from the state before it (held cube, held cube already at its goal) and its outcome:

  useful             grasp+ without a held cube, reach that brings the held cube to its goal, open at the goal
  grasp_holding      grasp while a cube is already in the hand (always fails)
  grasp_miss_snap    grasp- aimed outside the snap, but within 6 cm of an unplaced cube
  grasp_fail_in_snap grasp- inside the snap: the primitive itself failed (IK, planning, slip)
  grasp_miss_far     grasp- aimed 6 cm or more from every unplaced cube
  reach_repeat       reach while the held cube is already at its goal
  reach_empty        reach with nothing in the hand
  reach_off_goal     reach with a cube that does not end at its goal
  reach_fail         reach- with a cube (planning failed)
  open_empty         open with nothing in the hand
  drop_off_goal      open while holding a cube that is not at its goal

The observation size of the checkpoint decides whether the env gets the step count (--time-obs runs).
"""

import argparse
import collections

import numpy as np

from youbot_pnp.rl.hybrid_sac import HybridSAC
from youbot_pnp.rl.primitives import SNAP_TOL
from youbot_pnp.scripts.train_sac import EVAL_SEEDS, make_env

AT_GOAL = 0.01        # m, xy distance at which a held cube counts as being at its goal
FAR = 0.06            # m, a missed grasp this far from every unplaced cube is not a near miss (aff 0.5 in Run 16)
EXTRA_SEED0 = 30_000  # first of the unseen extra tasks (training seeds are random, eval seeds are 10_000-10_019)
CATEGORIES = ["useful", "reach_repeat", "grasp_holding", "grasp_miss_far", "grasp_miss_snap", "grasp_fail_in_snap",
              "reach_empty", "reach_off_goal", "reach_fail", "open_empty", "drop_off_goal"]


def xy_dist(a, b):
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))


def label(name, ok, held, held_at_goal, grasp_dist, base):
    if name == "grasp":
        if held:
            return "grasp_holding"
        if ok:
            return "useful"
        if grasp_dist >= FAR:
            return "grasp_miss_far"
        return "grasp_fail_in_snap" if grasp_dist < SNAP_TOL else "grasp_miss_snap"
    if name == "reach":
        if not held:
            return "reach_empty"
        if held_at_goal:
            return "reach_repeat"
        if not ok:
            return "reach_fail"
        return "useful" if xy_dist(base.world.scene.cube_pos(held), base.cfg.goals[held]) < AT_GOAL else "reach_off_goal"
    if not held:
        return "open_empty"
    return "useful" if held_at_goal else "drop_off_goal"


def run_episode(agent, env, deterministic, grasp_dists):
    obs, _ = env.reset()
    base = env.unwrapped
    done, steps, info, term = False, [], {}, False
    while not done:
        held = base._held_cube()
        held_at_goal = held is not None and xy_dist(base.world.scene.cube_pos(held), base.cfg.goals[held]) < AT_GOAL
        action, _ = agent.predict(obs, deterministic=deterministic)
        target = base._to_workspace(np.clip(action, -1, 1)[3:])  # the same mapping env.step uses
        grasp_dist = min((xy_dist(base.world.scene.cube_pos(c), target) for c in base._unplaced()), default=np.inf)
        obs, _, term, trunc, info = env.step(action)
        lab = label(info["primitive"], info["success"], held, held_at_goal, grasp_dist, base)
        if info["primitive"] == "grasp" and held is None:
            grasp_dists[lab].append(grasp_dist)
        steps.append(lab)
        done = term or trunc
    return dict(success=bool(info["is_success"]), placed=len(base.cubes) - len(base._unplaced()),
                lost=bool(term and not info["is_success"]), steps=steps)


def longest_waste_loop(steps):
    best, run, prev = ("", 0), 0, None
    for s in steps:
        run = run + 1 if s == prev else 1
        prev = s
        if s != "useful" and run > best[1]:
            best = (s, run)
    return best


def print_step_table(title, group):
    c = collections.Counter(s for e in group for s in e["steps"])
    total = sum(c.values())
    if not group:
        return
    print(f"\nsteps in {title} episodes ({total}, {total / len(group):.1f} per episode):")
    for k in CATEGORIES:
        if c[k]:
            print(f"  {k:18s} {c[k]:5d}  {c[k] / total:6.1%}  {c[k] / len(group):5.2f}/episode")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="a .pt file saved by train_hybrid.py")
    parser.add_argument("--cubes", type=int, default=4)
    parser.add_argument("--variant", default="fixed_goals")
    parser.add_argument("--extra-seeds", type=int, default=80, help="unseen tasks in addition to the 20 eval tasks")
    parser.add_argument("--deterministic", action="store_true", help="argmax policy as in eval/ (default: stochastic)")
    parser.add_argument("--traces", type=int, default=4, help="failed episodes to print step by step")
    args = parser.parse_args()

    agent = HybridSAC.load(args.checkpoint)
    time_obs = agent.obs_dim == 9 * args.cubes + 8
    seeds = list(EVAL_SEEDS) + list(range(EXTRA_SEED0, EXTRA_SEED0 + args.extra_seeds))
    env = make_env(args.cubes, args.variant, seeds=seeds, **({"time_obs": True} if time_obs else {}))()

    grasp_dists = collections.defaultdict(list)
    episodes = []
    for i in range(len(seeds)):
        episodes.append(run_episode(agent, env, args.deterministic, grasp_dists))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(seeds)} episodes", flush=True)
    env.close()

    succ = [e for e in episodes if e["success"]]
    fail = [e for e in episodes if not e["success"]]
    n_eval = len(EVAL_SEEDS)
    print(f"\n{args.checkpoint}  ({'deterministic' if args.deterministic else 'stochastic'}, time_obs={time_obs})")
    print(f"episodes {len(episodes)}: success {len(succ)} ({len(succ) / len(episodes):.0%}), "
          f"on the {n_eval} eval tasks {sum(e['success'] for e in episodes[:n_eval])}/{n_eval}")
    if succ:
        print(f"successful episodes: mean length {np.mean([len(e['steps']) for e in succ]):.1f} "
              f"(minimum {3 * args.cubes})")
    print(f"failed episodes: {len(fail)}, cube lost {sum(e['lost'] for e in fail)}, "
          f"cubes placed histogram {np.bincount([e['placed'] for e in fail], minlength=args.cubes + 1).tolist()}")

    print_step_table("successful", succ)
    print_step_table("failed", fail)

    dominant = collections.Counter()
    loops = collections.Counter()
    for e in fail:
        waste = collections.Counter(s for s in e["steps"] if s != "useful")
        dominant["cube_lost" if e["lost"] else (waste.most_common(1)[0][0] if waste else "none")] += 1
        kind, length = longest_waste_loop(e["steps"])
        if length >= 4:
            loops[kind] += 1
    print(f"\nfailed episodes by most frequent wasted step: {dict(dominant.most_common())}")
    print(f"failed episodes with a loop of >= 4 identical wasted steps: {dict(loops.most_common())} of {len(fail)}")

    print(f"\ngrasp target distance to the nearest unplaced cube (cm; snap {100 * SNAP_TOL:.0f} cm), "
          f"grasps with an empty hand:")
    for k, v in grasp_dists.items():
        v = 100 * np.array(v)
        print(f"  {k:18s} n={len(v):4d}  median {np.median(v):5.2f}  p10 {np.percentile(v, 10):5.2f}  "
              f"p90 {np.percentile(v, 90):5.2f}")

    if fail and args.traces:
        print("\nfailed traces (OK = useful step):")
        for e in fail[:args.traces]:
            print(f"  placed {e['placed']}: " + " ".join("OK" if s == "useful" else s for s in e["steps"]))


if __name__ == "__main__":
    main()
