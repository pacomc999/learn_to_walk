"""Watch a snapshot of the duck walk in a live window.

Run from the project root, for example:
    python -m duck.view_snapshot runs/duck_v1
    python -m duck.view_snapshot runs/duck_v1 --snapshot 1007616
    python -m duck.view_snapshot runs/duck_v1 --speed 0.6
The duck starts again after each fall or after 20 seconds. Close the window to stop.
"""
import argparse
import time
from pathlib import Path

import mujoco.viewer

from duck.run_settings import add_settings_arguments, settings_or_exit
from duck.duck_env import EVALUATION_TARGET_SPEED, DuckWalkEnv
from duck.floor import roughness_argument
from duck.policy import choose_snapshot_or_exit, load_policy

# Walk until the duck falls or time runs out, keeping pace with the clock
# (one control step takes 0.02 s of real time for the standard body, less for faster reflexes)
def _walk_one_attempt(env: DuckWalkEnv, policy, viewer, seed: int) -> None:
    seconds_per_step = env._control_step_seconds()
    observation, _ = env.reset(seed=seed)
    finished = False
    while viewer.is_running() and not finished:
        step_started = time.perf_counter()
        observation, _, fell, timed_out, _ = env.step(policy(observation))
        viewer.sync()
        finished = fell or timed_out
        # Sleep for whatever is left of this step's real time
        time.sleep(max(0.0, seconds_per_step - (time.perf_counter() - step_started)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a snapshot of the duck.")
    parser.add_argument("run_dir", type=Path, help="run folder, for example runs/duck_v1")
    parser.add_argument("--snapshot", type=int, default=None, help="step count of the snapshot (default: latest)")
    parser.add_argument("--speed", type=float, default=EVALUATION_TARGET_SPEED, help="speed to ask for, in metres per second")
    parser.add_argument("--roughness", type=roughness_argument, default=0.0, help="height of the cobblestones in metres (default 0, a flat floor)")
    add_settings_arguments(parser)
    arguments = parser.parse_args()
    snapshot = choose_snapshot_or_exit(arguments.run_dir, arguments.snapshot)
    world, body = settings_or_exit(arguments.run_dir, arguments.world, arguments.body)
    policy = load_policy(snapshot)
    env = DuckWalkEnv(world=world, body=body, target_speed=arguments.speed, roughness=arguments.roughness)
    print(f"Showing the snapshot from {snapshot.steps:,} steps at {arguments.speed} m/s. Close the window to stop.")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        attempt = 0
        while viewer.is_running():
            _walk_one_attempt(env, policy, viewer, seed=attempt)
            attempt += 1
    env.close()


if __name__ == "__main__":
    main()
