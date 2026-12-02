"""Small diagnostics for the Hybrid SAC action representation and 4-cube episodes.

Examples:
  python youbot_pnp/scripts/check_hybrid.py --mode self-test
  python youbot_pnp/scripts/check_hybrid.py --mode oracle --cubes 4 --variant fixed_goals --seeds 5
  python youbot_pnp/scripts/check_hybrid.py --mode policy --checkpoint runs/NAME/final.pt --cubes 4 --variant fixed_goals --seeds 5

All environment modes keep the requested number of cubes active; no cube-count curriculum is used.
"""

import argparse
import contextlib
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from youbot_pnp.rl.hybrid_sac import (
    ACTIVE_PARAM_DIMS, PARAM_MASK, HybridPolicy, HybridSAC, N_PARAM, N_PRIM,
)

PRIMITIVES = ("grasp", "reach", "open")


def self_test():
    print("[1/5] Checking parameter masks...")
    mean = torch.zeros(4, N_PRIM, N_PARAM)
    std = torch.ones_like(mean)
    x, logp = HybridPolicy.sample_params(mean, std)
    mask = PARAM_MASK.unsqueeze(0).expand(4, -1, -1)
    assert torch.equal(x * (1 - mask), torch.zeros_like(x))
    assert torch.equal(logp[:, 2], torch.zeros(4))
    print("  PASS: grasp uses 2 dims, reach 3, open 0; inactive log-probs are zero")

    print("[2/5] Checking random and deterministic environment actions...")
    random_actions = HybridSAC.random_action(128)
    chosen = random_actions[:, :N_PRIM].argmax(axis=1)
    assert np.allclose(random_actions[:, N_PRIM:] * (1 - PARAM_MASK.numpy()[chosen]), 0.0)
    agent = HybridSAC(obs_dim=10, batch_size=8, buffer_size=32, hidden=(32, 32), seed=123)
    for deterministic in (False, True):
        actions, _ = agent.predict(np.zeros((32, 10), dtype=np.float32), deterministic=deterministic)
        selected = actions[:, :N_PRIM].argmax(axis=1)
        assert np.allclose(actions[:, N_PRIM:] * (1 - PARAM_MASK.numpy()[selected]), 0.0)
    print("  PASS: inactive dimensions are zero for random, stochastic and deterministic actions")

    print("[3/5] Checking a complete gradient update...")
    rng = np.random.default_rng(123)
    for _ in range(24):
        obs = rng.normal(size=10).astype(np.float32)
        action = HybridSAC.random_action(1)[0]
        next_obs = rng.normal(size=10).astype(np.float32)
        agent.buffer.add(obs, action, float(rng.normal()), next_obs, 0.0)
    stats = agent.update(step=1)
    assert all(math.isfinite(float(v)) for v in stats.values()), stats
    print("  PASS: one update completed; all losses, temperatures and Q diagnostics are finite")

    print("[4/5] Checking target entropy accounting...")
    expected_dims = float((torch.softmax(torch.zeros(1, N_PRIM), -1) * ACTIVE_PARAM_DIMS).sum())
    expected_target = agent.param_entropy_factor * expected_dims
    assert abs(expected_target - agent.param_entropy_factor * (5.0 / 3.0)) < 1e-6
    print(f"  PASS: uniform policy has expected active dimensions={expected_dims:.3f}, target H={expected_target:.3f}")

    print("[5/5] Checking checkpoint round-trip...")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hybrid_test.pt"
        agent.save(path)
        loaded = HybridSAC.load(path)
        a1, _ = agent.predict(np.zeros(10, np.float32), deterministic=True)
        a2, _ = loaded.predict(np.zeros(10, np.float32), deterministic=True)
        assert np.allclose(a1, a2, atol=1e-6)
    print("  PASS: checkpoint loads and deterministic action matches")
    print("\nSELF-TEST PASSED. This validates the Hybrid SAC implementation, not task success in MuJoCo.")


def _episode(env, policy, seed, oracle=False, trace=True):
    from youbot_pnp.scripts.check_oracle import oracle_step, to_action

    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)

    done, total_reward, steps = False, 0.0, 0

    while not done:
        probs = None

        # Estado ANTES de ejecutar la acción.
        state_held = env._held_cube()

        if state_held is None:
            state_dist = None
        else:
            state_dist = float(
                np.linalg.norm(
                    env.world.scene.cube_pos(state_held)
                    - env.cfg.goals[state_held]
                )
            )

        if oracle:
            choice = oracle_step(env)
            if choice is None:
                break

            name, target = choice
            action = to_action(name, target)

        else:
            # Obtener las probabilidades del actor.
            device = next(policy.policy.parameters()).device

            obs_t = torch.as_tensor(
                obs,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():
                logits, _, _ = policy.policy(obs_t)
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

            # Acción determinista habitual.
            action, _ = policy.predict(obs, deterministic=True)
            target = env._to_workspace(action[3:])

            print(f"    ACTION_PARAMS={np.round(action[3:], 4)} "
                f"WORKSPACE_TARGET={np.round(target, 4)}")

            name = PRIMITIVES[int(np.argmax(action[:3]))]
            target = env._to_workspace(action[3:])

        with contextlib.redirect_stdout(io.StringIO()):
            next_obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        total_reward += float(reward)
        steps += 1
        obs = next_obs

        if trace:
            held = env._held_cube()
            placed = sum(env._is_placed(c) for c in env.cubes)

            if held is None:
                distance = None
            else:
                distance = float(
                    np.linalg.norm(
                        env.world.scene.cube_pos(held)
                        - env.cfg.goals[held]
                    )
                )

            dist_text = "-" if distance is None else f"{distance:.3f}m"
            state_dist_text = (
                "-" if state_dist is None else f"{state_dist:.3f}m"
            )

            if probs is None:
                prob_text = "oracle"
            else:
                prob_text = (
                    f"G={probs[0]:.3f} "
                    f"R={probs[1]:.3f} "
                    f"O={probs[2]:.3f}"
                )

            print(
                f"    step={steps:02d} "
                f"primitive={name:5s} "
                f"P[{prob_text}] "
                f"state_held={state_held or '-'} "
                f"state_dist={state_dist_text} "
                f"success={str(bool(info['success'])):5s} "
                f"aff={info['aff']:.3f} "
                f"placed={placed}/{len(env.cubes)} "
                f"held_after={held or '-'} "
                f"dist_after={dist_text} "
                f"reward={reward:+.3f}"
            )

    success = bool(env._all_placed())
    placed = sum(env._is_placed(c) for c in env.cubes)

    return success, steps, total_reward, placed


def run_env_mode(args):
    from ompl import util as ou
    from youbot_pnp.rl.env import YouBotPnPEnv

    ou.setLogLevel(ou.LOG_ERROR)
    env = YouBotPnPEnv(n_cubes=args.cubes, variant=args.variant, curriculum=False)
    policy = HybridSAC.load(args.checkpoint) if args.mode == "policy" else None
    successes, rewards, placed_counts = [], [], []
    try:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            print(f"\n=== seed {seed} | mode={args.mode} | cubes={args.cubes} | variant={args.variant} ===")
            ok, steps, reward, placed = _episode(env, policy, seed, oracle=(args.mode == "oracle"), trace=not args.quiet)
            successes.append(ok)
            rewards.append(reward)
            placed_counts.append(placed)
            print(f"  RESULT: {'SUCCESS' if ok else 'FAIL'} | placed={placed}/{args.cubes} | steps={steps} | return={reward:.3f}")
    finally:
        env.close()

    print("\n========== SUMMARY ==========")
    print(f"success: {sum(successes)}/{len(successes)} ({100*np.mean(successes):.1f}%)")
    print(f"mean placed: {np.mean(placed_counts):.2f}/{args.cubes}")
    print(f"mean return: {np.mean(rewards):.3f}")
    print("Note: this is a small diagnostic sample, not a statistically conclusive evaluation.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "oracle", "policy"), default="self-test")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--cubes", type=int, default=4)
    parser.add_argument("--variant", default="fixed_goals")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=10_000)
    parser.add_argument("--quiet", action="store_true", help="hide per-step trace")
    args = parser.parse_args()

    if args.mode == "self-test":
        self_test()
    else:
        if args.mode == "policy" and not args.checkpoint:
            parser.error("--checkpoint is required with --mode policy")
        run_env_mode(args)


if __name__ == "__main__":
    main()