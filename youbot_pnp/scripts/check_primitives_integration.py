import numpy as np
from ompl import util as ou

from youbot_pnp.rl.env import YouBotPnPEnv


def main():
    ou.setLogLevel(ou.LOG_ERROR)

    env = YouBotPnPEnv(
        n_cubes=1,
        variant="fixed_goals",
        curriculum=False
    )

    try:
        env.reset(seed=10000)

        cube = env.cubes[0]
        start = env.world.scene.cube_pos(cube).copy()
        goal = np.asarray(env.cfg.goals[cube], dtype=float)

        print("\n========== PRIMITIVE INTEGRATION TEST ==========")
        print(f"Cube:  {cube}")
        print(f"Start: {np.round(start, 4)}")
        print(f"Goal:  {np.round(goal, 4)}")

        # ------------------------------------------------
        # 1. GRASP
        # ------------------------------------------------
        print("\n[1] GRASP")

        grasp_target = np.append(start, 0.0)
        ok, sim_time = env.primitives["grasp"].execute(grasp_target)

        held = env._held_cube()

        print(f"Returned success: {ok}")
        print(f"Held cube:        {held}")
        print(f"Simulation time:  {sim_time:.3f}s")

        if not ok or held != cube:
            print("FAIL: could not grasp the cube.")
            return

        # ------------------------------------------------
        # 2. SECOND GRASP WHILE HOLDING
        # ------------------------------------------------
        print("\n[2] GRASP AGAIN WHILE HOLDING")

        ok_second, sim_time = env.primitives["grasp"].execute(grasp_target)
        held_after = env._held_cube()

        print(f"Returned success: {ok_second}")
        print(f"Held cube after:  {held_after}")
        print(f"Simulation time:  {sim_time:.3f}s")

        if ok_second or held_after != cube:
            print("FAIL: second grasp did not preserve expected behavior.")
            return

        print("PASS: second grasp failed safely; cube remains held.")

        # ------------------------------------------------
        # 3. REACH
        # ------------------------------------------------
        print("\n[3] REACH")

        ok_reach, sim_time = env.primitives["reach"].execute(goal)

        held_after_reach = env._held_cube()
        pos_after_reach = env.world.scene.cube_pos(cube).copy()
        distance = np.linalg.norm(pos_after_reach - goal)

        print(f"Returned success: {ok_reach}")
        print(f"Held cube:        {held_after_reach}")
        print(f"Cube position:    {np.round(pos_after_reach, 4)}")
        print(f"Distance to goal: {distance:.4f}m")
        print(f"Simulation time:  {sim_time:.3f}s")

        if not ok_reach or held_after_reach != cube:
            print("FAIL: reach failed or cube was released.")
            return

        # ------------------------------------------------
        # 4. OPEN
        # ------------------------------------------------
        print("\n[4] OPEN")

        ok_open, sim_time = env.primitives["open"].execute(None)

        pos_after_open = env.world.scene.cube_pos(cube).copy()
        distance = np.linalg.norm(pos_after_open - goal)
        held_after_open = env._held_cube()
        placed = env._is_placed(cube)

        print(f"Returned success: {ok_open}")
        print(f"Held cube:        {held_after_open}")
        print(f"Cube position:    {np.round(pos_after_open, 4)}")
        print(f"Distance to goal: {distance:.4f}m")
        print(f"Placed:           {placed}")
        print(f"Simulation time:  {sim_time:.3f}s")

        # ------------------------------------------------
        # FINAL RESULT
        # ------------------------------------------------
        print("\n========== FINAL RESULT ==========")

        if ok_open and held_after_open is None and placed:
            print("INTEGRATION TEST PASSED")
            print("GRASP -> GRASP (safe failure) -> REACH -> OPEN")
            print("The cube was physically placed at its goal.")
        else:
            print("INTEGRATION TEST FAILED")
            print("Open returned success does not guarantee placement.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
