"""Offline/online replay buffer for RLPD-style training."""

import numpy as np
import torch

from youbot_pnp.rl.hybrid_sac import ReplayBuffer


class RLPDReplayBuffer:
    def __init__(
        self,
        obs_dim,
        offline_path,
        online_size=300_000,
        offline_ratio=0.5,
        seed=0,
    ):
        if not 0.0 < offline_ratio < 1.0:
            raise ValueError("offline_ratio must be between 0 and 1")

        self.rng = np.random.default_rng(seed)
        self.offline_ratio = offline_ratio

        data = np.load(offline_path)

        self.offline = {
            "obs": np.asarray(data["observations"], dtype=np.float32),
            "act": np.asarray(data["actions"], dtype=np.float32)[:, :6],
            "rew": np.asarray(data["rewards"], dtype=np.float32),
            "next_obs": np.asarray(data["next_observations"], dtype=np.float32),
            # Only true terminal states stop Bellman bootstrapping.
            "done": np.asarray(data["terminated"], dtype=np.float32),
        }

        self.offline_size = len(self.offline["obs"])

        if self.offline_size == 0:
            raise ValueError("Offline dataset is empty")

        expected_shapes = {
            "obs": (self.offline_size, obs_dim),
            "act": (self.offline_size, 6),
            "rew": (self.offline_size,),
            "next_obs": (self.offline_size, obs_dim),
            "done": (self.offline_size,),
        }

        for key, expected in expected_shapes.items():
            if self.offline[key].shape != expected:
                raise ValueError(
                    f"Invalid offline shape for {key}: "
                    f"{self.offline[key].shape}, expected {expected}"
                )
            if not np.isfinite(self.offline[key]).all():
                raise ValueError(f"Non-finite values in offline {key}")

        self.online = ReplayBuffer(obs_dim, online_size)

    @property
    def online_size(self):
        return self.online.n

    def add(self, obs, act, rew, next_obs, done):
        """Add a transition to the online buffer."""
        self.online.add(obs, act, rew, next_obs, done)

    def sample(self, batch_size):
        """Return a shuffled batch containing offline and online transitions."""
        n_offline = int(round(batch_size * self.offline_ratio))
        n_online = batch_size - n_offline

        if self.online.n == 0:
            raise RuntimeError(
                "Cannot sample mixed batch: online buffer is empty"
            )

        offline_idx = self.rng.integers(
            0, self.offline_size, size=n_offline
        )
        online_batch = self.online.sample(n_online)

        batch = {
            key: torch.as_tensor(self.offline[key][offline_idx])
            for key in ("obs", "act", "rew", "next_obs", "done")
        }

        for key in batch:
            batch[key] = torch.cat((batch[key], online_batch[key]), dim=0)

        permutation = torch.randperm(batch_size)

        return {
            key: value[permutation]
            for key, value in batch.items()
        }
