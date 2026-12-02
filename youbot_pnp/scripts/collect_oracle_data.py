"""Collect successful Oracle demonstrations for offline RL.

Example:
    python -m youbot_pnp.scripts.collect_oracle_data \
        --episodes 200 --cubes 4 --variant fixed_goals

The collector uses the same YouBotPnPEnv.step() interface and the same scripted
policy as check_oracle.py. It does not modify the environment or reward.
Only complete, successful episodes are written to the dataset.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np


def collect_episode(env, seed, oracle_step, to_action):
    """Run one deterministic Oracle episode and return its transitions + metadata."""
    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
        observations, actions, rewards, next_observations = [], [], [], []
        terminated_flags, truncated_flags = [], []
        primitives, primitive_success, affordances, sim_times = [], [], [], []
        episode_return = 0.0
        done = False

        while not done:
            choice = oracle_step(env)
            if choice is None:
                break

            name, target = choice
            action = to_action(name, target)
            next_obs, reward, terminated, truncated, info = env.step(action)

            observations.append(np.asarray(obs, dtype=np.float32).copy())
            actions.append(np.asarray(action, dtype=np.float32).copy())
            rewards.append(float(reward))
            next_observations.append(np.asarray(next_obs, dtype=np.float32).copy())
            terminated_flags.append(bool(terminated))
            truncated_flags.append(bool(truncated))
            primitives.append(name)
            primitive_success.append(bool(info["success"]))
            affordances.append(float(info["aff"]))
            sim_times.append(float(info["sim_time"]))

            obs = next_obs
            episode_return += float(reward)
            done = bool(terminated or truncated)

    success = bool(env._all_placed())
    task = {
        "starts": {k: list(map(float, v)) for k, v in env.cfg.starts.items()},
        "goals": {k: list(map(float, v)) for k, v in env.cfg.goals.items()},
    }
    return {
        "seed": int(seed),
        "success": success,
        "length": len(actions),
        "return": float(episode_return),
        "task": task,
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "next_observations": next_observations,
        "terminated": terminated_flags,
        "truncated": truncated_flags,
        "primitives": primitives,
        "primitive_success": primitive_success,
        "affordances": affordances,
        "sim_times": sim_times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200,
                        help="number of Oracle episodes/seeds to attempt (default: 200)")
    parser.add_argument("--cubes", type=int, default=4)
    parser.add_argument("--variant", default="fixed_goals")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/oracle_4cube_fixed/demonstrations.npz"))
    parser.add_argument("--allow-failures", action="store_true",
                        help="save successful episodes even if some attempted episodes fail")
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.cubes <= 0:
        parser.error("--cubes must be positive")

    # Delay simulator imports until after argument parsing so --help works without
    # loading MuJoCo/OMPL and their native dependencies.
    from ompl import util as ou
    from youbot_pnp.rl.env import YouBotPnPEnv
    from youbot_pnp.scripts.check_oracle import oracle_step, to_action

    ou.setLogLevel(ou.LOG_ERROR)
    env = YouBotPnPEnv(n_cubes=args.cubes, variant=args.variant)
    episodes, failures = [], []

    for seed in range(args.first_seed, args.first_seed + args.episodes):
        ep = collect_episode(env, seed, oracle_step, to_action)
        if ep["success"]:
            episodes.append(ep)
            print(f"seed {seed}: OK  {ep['length']:2d} transitions  return={ep['return']:.3f}", flush=True)
        else:
            failures.append({
                "seed": ep["seed"],
                "length": ep["length"],
                "return": ep["return"],
                "primitives": ep["primitives"],
                "primitive_success": ep["primitive_success"],
            })
            print(f"seed {seed}: FAIL {ep['length']:2d} transitions", flush=True)

    print(f"\nOracle collection: {len(episodes)}/{args.episodes} successful episodes")
    if failures and not args.allow_failures:
        raise SystemExit(
            "Dataset not written: at least one Oracle episode failed. "
            "Inspect the seeds above, or rerun with --allow-failures to retain only successes."
        )
    if not episodes:
        raise SystemExit("Dataset not written: no successful Oracle episodes.")

    # Flatten complete episodes into transition arrays. episode_id preserves boundaries.
    obs = np.concatenate([np.asarray(ep["observations"], dtype=np.float32) for ep in episodes])
    actions = np.concatenate([np.asarray(ep["actions"], dtype=np.float32) for ep in episodes])
    rewards = np.concatenate([np.asarray(ep["rewards"], dtype=np.float32) for ep in episodes])
    next_obs = np.concatenate([np.asarray(ep["next_observations"], dtype=np.float32) for ep in episodes])
    terminated = np.concatenate([np.asarray(ep["terminated"], dtype=np.bool_) for ep in episodes])
    truncated = np.concatenate([np.asarray(ep["truncated"], dtype=np.bool_) for ep in episodes])
    episode_id = np.concatenate([
        np.full(ep["length"], i, dtype=np.int32) for i, ep in enumerate(episodes)
    ])
    step_index = np.concatenate([
        np.arange(ep["length"], dtype=np.int32) for ep in episodes
    ])
    primitive_names = np.asarray(["grasp", "reach", "open"])
    primitive_ids = np.concatenate([
        np.asarray([int(np.where(primitive_names == name)[0][0]) for name in ep["primitives"]],
                   dtype=np.int8)
        for ep in episodes
    ])
    primitive_success = np.concatenate([
        np.asarray(ep["primitive_success"], dtype=np.bool_) for ep in episodes
    ])
    affordances = np.concatenate([
        np.asarray(ep["affordances"], dtype=np.float32) for ep in episodes
    ])
    sim_times = np.concatenate([
        np.asarray(ep["sim_times"], dtype=np.float32) for ep in episodes
    ])

    metadata = {
        "format_version": 1,
        "algorithm_source": "scripted oracle via YouBotPnPEnv.step",
        "n_cubes": args.cubes,
        "variant": args.variant,
        "requested_episodes": args.episodes,
        "successful_episodes": len(episodes),
        "failed_episodes": failures,
        "successful_seeds": [ep["seed"] for ep in episodes],
        "episode_returns": [ep["return"] for ep in episodes],
        "episode_lengths": [ep["length"] for ep in episodes],
        "tasks": [ep["task"] for ep in episodes],
        "primitive_names": primitive_names.tolist(),
        "action_format": "7D Box: argmax(action[:3]) selects grasp/reach/open; action[3:6] encodes xyz; action[6] yaw unused by current primitives",
        "reward_source": "unchanged YouBotPnPEnv.step reward",
    }

    # Basic consistency checks before writing.
    n = len(actions)
    assert obs.shape[0] == next_obs.shape[0] == rewards.shape[0] == n
    assert actions.shape == (n, 7)
    assert obs.shape[1] == env.observation_space.shape[0]
    assert np.isfinite(obs).all() and np.isfinite(actions).all()
    assert np.isfinite(rewards).all() and np.isfinite(next_obs).all()
    assert len(episodes) == len(set(ep["seed"] for ep in episodes))
    for i in range(len(episodes)):
        indices = np.flatnonzero(episode_id == i)
        assert len(indices) > 0
        assert terminated[indices[-1]] or truncated[indices[-1]]
        assert not (terminated[indices[:-1]] | truncated[indices[:-1]]).any()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=obs,
        actions=actions,
        rewards=rewards,
        next_observations=next_obs,
        terminated=terminated,
        truncated=truncated,
        dones=terminated | truncated,
        episode_id=episode_id,
        step_index=step_index,
        primitive_ids=primitive_ids,
        primitive_success=primitive_success,
        affordances=affordances,
        sim_times=sim_times,
        metadata_json=np.asarray(json.dumps(metadata)),
    )

    print("\nDataset saved:", args.output)
    print("Transitions:", n)
    print("Observation shape:", obs.shape)
    print("Action shape:", actions.shape)
    print("Primitive counts:", {
        name: int(np.sum(primitive_ids == i)) for i, name in enumerate(primitive_names)
    })
    print("All saved episodes complete and successful.")


if __name__ == "__main__":
    main()