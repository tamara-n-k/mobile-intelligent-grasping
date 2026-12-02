import numpy as np

from youbot_pnp.rl.env import YouBotPnPEnv, LAMBDA, CUBE_Z


class RelativeGraspEnv(YouBotPnPEnv):
    """
    SAC environment with explicit cube selection.

    Action:
      0:3   primitive scores (grasp, reach, open)
      3:7   cube-selection scores
      7:11  workspace parameters for Reach

    Grasp uses the exact position of the selected unplaced cube.
    """

    def __init__(self, n_cubes=4, variant="random"):
        super().__init__(n_cubes=n_cubes, variant=variant)

        from gymnasium import spaces
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(11,),
            dtype=np.float32,
        )

    def _select_cube(self, scores):
        unplaced = set(self._unplaced())

        candidates = [
            (float(scores[i]), cube)
            for i, cube in enumerate(self.cubes)
            if cube in unplaced
        ]

        if not candidates:
            return None

        return max(candidates, key=lambda item: item[0])[1]

    def step(self, action):
        action = np.clip(
            np.asarray(action, dtype=float),
            -1.0,
            1.0,
        )

        name = ["grasp", "reach", "open"][int(np.argmax(action[:3]))]
        selected_cube = None

        if name == "grasp":
            selected_cube = self._select_cube(action[3:7])

            if selected_cube is None:
                target = np.zeros(4, dtype=float)
            else:
                cube_pos = self.world.scene.cube_pos(selected_cube)

                target = np.array([
                    cube_pos[0],
                    cube_pos[1],
                    CUBE_Z,
                    0.0,
                ])

        elif name == "reach":
            target = self._to_workspace(action[7:11])

        else:
            target = np.zeros(4, dtype=float)

        aff = self._affordance(name, target)
        phi_before = self.prev_phi

        success, sim_time = self.primitives[name].execute(target)

        self.n_steps += 1
        self.last_success = success

        all_placed = self._all_placed()
        cube_lost = self._cube_lost()
        terminated = all_placed or cube_lost
        truncated = self.n_steps >= self.max_steps

        phi_after = self._potential()
        self.prev_phi = phi_after

        # Potential-based shaping: gamma * Phi(s') - Phi(s).
        # GAMMA must match the discount factor used by SAC (0.99).
        gamma = 0.99
        next_potential = 0.0 if terminated else phi_after
        reward = gamma * next_potential - phi_before

        if all_placed:
            reward += 10.0
        if not success:
            reward -= 0.1
        if cube_lost:
            reward -= 5.0

        reward -= LAMBDA * (1 - aff)

        info = {
            "primitive": name,
            "success": success,
            "aff": aff,
            "sim_time": sim_time,
            "is_success": self._all_placed(),
            "selected_cube": selected_cube,
        }

        return (
            self._obs(),
            reward,
            terminated,
            truncated,
            info,
        )
