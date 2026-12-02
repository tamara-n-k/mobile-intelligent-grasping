import argparse
import contextlib
import io
import time
from pathlib import Path

from ompl import util as ou
import gymnasium as gym
import torch

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback, CallbackList, CheckpointCallback, EvalCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from youbot_pnp.rl.relative_env import RelativeGraspEnv

PRIMITIVES = ["grasp", "reach", "open"]
CUBES = ["cube_red", "cube_green", "cube_blue", "cube_yellow"]
EVAL_SEEDS = range(10_000, 10_020)
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


class Quiet(gym.Wrapper):
    def reset(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.env.reset(**kwargs)

    def step(self, action):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.env.step(action)


class FixedSeeds(gym.Wrapper):
    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds, self.i = list(seeds), 0

    def reset(self, **kwargs):
        kwargs["seed"] = self.seeds[self.i % len(self.seeds)]
        self.i += 1
        return self.env.reset(**kwargs)


def make_env(n_cubes, variant, seeds=None):
    def _init():
        ou.setLogLevel(ou.LOG_WARN)
        env = Quiet(RelativeGraspEnv(n_cubes=n_cubes, variant=variant))
        if seeds is not None:
            env = FixedSeeds(env, seeds)
        return Monitor(env)
    return _init


class PrimitiveStats(BaseCallback):
    def _on_step(self):
        for info in self.locals["infos"]:
            name = info["primitive"]
            self.logger.record_mean("primitives/aff", info["aff"])
            self.logger.record_mean(
                "primitives/failure_rate", float(not info["success"])
            )
            for p in PRIMITIVES:
                self.logger.record_mean(
                    f"primitives/chosen_{p}", float(name == p)
                )
            self.logger.record_mean(
                f"primitives/success_{name}", float(info["success"])
            )
        return True


class CubeSelectionStats(BaseCallback):
    def _on_step(self):
        for info in self.locals["infos"]:
            if info["primitive"] == "grasp":
                selected = info["selected_cube"]
                for cube in CUBES:
                    self.logger.record_mean(
                        f"cubes/selected_{cube}",
                        float(selected == cube)
                    )
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--cubes", type=int, default=4)
    parser.add_argument("--variant", default="random")
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--utd", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.set_num_threads(2)

    run = args.name or (
        f"sac_relative_{args.cubes}cube_{args.variant}_"
        f"s{args.seed}_{time.strftime('%m%d_%H%M')}"
    )
    out = str(RUNS_DIR / run)
    Path(out).mkdir(parents=True, exist_ok=True)

    train_env = SubprocVecEnv(
        [make_env(args.cubes, args.variant) for _ in range(args.envs)],
        start_method="forkserver",
    )
    eval_env = DummyVecEnv([
        make_env(args.cubes, args.variant, seeds=EVAL_SEEDS)
    ])

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_starts=args.learning_starts,
        buffer_size=300_000,
        batch_size=256,
        gamma=0.99,
        train_freq=1,
        gradient_steps=args.utd * args.envs,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=out,
        device="cpu",
        seed=args.seed,
        verbose=1,
    )

    callbacks = CallbackList([
        PrimitiveStats(),
        CubeSelectionStats(),
        EvalCallback(
            eval_env,
            n_eval_episodes=len(EVAL_SEEDS),
            eval_freq=max(1, args.eval_every // args.envs),
            best_model_save_path=out,
            log_path=out,
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=max(1, 25_000 // args.envs),
            save_path=out,
            name_prefix="sac_relative",
        ),
    ])

    try:
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            tb_log_name="tb",
            log_interval=20,
        )
        model.save(f"{out}/final")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
