import time

from stable_baselines3.common.vec_env import SubprocVecEnv

from youbot_pnp.scripts.train_sac import make_env
from youbot_pnp.rl.hybrid_sac import HybridSAC


def main():
    n_envs = 4

    print(f"Creando SubprocVecEnv con {n_envs} workers...", flush=True)

    envs = SubprocVecEnv(
        [make_env(1, "random") for _ in range(n_envs)],
        start_method="forkserver"
    )

    try:
        print("Ejecutando reset...", flush=True)
        obs = envs.reset()
        print("Reset completado:", obs.shape, flush=True)

        for i in range(50):
            actions = HybridSAC.random_action(n_envs)

            print(f"\nPaso vectorial {i + 1}/50...", flush=True)
            start = time.time()

            obs, rewards, dones, infos = envs.step(actions)

            elapsed = time.time() - start

            print(f"Tiempo total: {elapsed:.2f}s", flush=True)

            for j in range(n_envs):
                print(
                    f"  Worker {j}: "
                    f"primitive={infos[j]['primitive']} | "
                    f"reward={rewards[j]:.3f} | "
                    f"done={dones[j]}",
                    flush=True
                )

            if elapsed > 2.0:
                print("AVISO: paso vectorial lento.", flush=True)

    finally:
        print("\nCerrando workers...", flush=True)
        envs.close()
        print("Workers cerrados.", flush=True)


if __name__ == "__main__":
    main()
