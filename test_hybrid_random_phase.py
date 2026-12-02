import time
import numpy as np

from stable_baselines3.common.vec_env import SubprocVecEnv
from youbot_pnp.scripts.train_sac import make_env
from youbot_pnp.rl.hybrid_sac import HybridSAC


def main():
    n_envs = 4
    n_steps = 1300

    envs = SubprocVecEnv(
        [make_env(1, "random") for _ in range(n_envs)],
        start_method="forkserver"
    )

    try:
        obs = envs.reset()
        agent = HybridSAC(obs.shape[1], seed=0)

        slow_steps = []

        for step in range(n_steps):
            actions = agent.random_action(n_envs)

            start = time.time()
            obs, rewards, dones, infos = envs.step(actions)
            elapsed = time.time() - start

            if elapsed > 1.0:
                slow_steps.append((step + 1, elapsed))

            if (step + 1) % 25 == 0:
                print(
                    f"Step {step + 1}/{n_steps} | "
                    f"elapsed={elapsed:.2f}s | "
                    f"slow_steps={len(slow_steps)}",
                    flush=True
                )

        print("\nPrueba completada.")
        print("Pasos lentos:", slow_steps)

    finally:
        envs.close()


if __name__ == "__main__":
    main()
