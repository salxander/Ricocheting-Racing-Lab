"""Lesson 5.1. Run python racing_env.py to drive straight without a window."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from car import Car
from configs import ACTIVE_TRACK, FIXED_DT, MAX_SPEED, MAX_STEPS, SENSOR_ANGLES, SENSOR_LENGTH
from geometry import sensor_distances
from reward_experiment import calculate_reward
from track import Track


class RacingEnv(gym.Env):
    def __init__(self, track_data=ACTIVE_TRACK):
        super().__init__()
        self.track = Track(track_data)
        # Actions are throttle and steering. Observations end with speed.
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            0.0, 1.0, (len(SENSOR_ANGLES) + 1,), dtype=np.float32
        )

    def _observe(self):
        readings = np.empty(self.observation_space.shape, dtype=np.float32)
        readings[:len(SENSOR_ANGLES)] = sensor_distances(
            self.car, self.track.wall_array, SENSOR_ANGLES, SENSOR_LENGTH
        )
        readings[len(SENSOR_ANGLES)] = self.car.speed / MAX_SPEED
        return readings

    def _progress(self):
        # The original fitness awards 1000 points per checkpoint.
        return self.car.calculate_fitness(self.track.checkpoints, self.track.gate_geometry) / 1000.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.car = Car(*self.track.starting_position,
                       self.track.starting_angle, (0, 255, 0))
        self.steps = 0
        self.progress = self._progress()
        return self._observe(), {}

    def step(self, action):
        throttle, steering = map(float, action)
        self.car.update(throttle, steering, FIXED_DT)
        self.steps += 1

        crashed = bool(self.track.check_collision(self.car))
        crossed = False
        if not crashed:
            crossed = self.car.check_checkpoint(self.track.checkpoints)
        lap_finished = crossed and self.car.next_checkpoint == 0

        # A crash ends this attempt without credit for crossing a wall.
        current = self.progress if crashed else self._progress()
        reward = calculate_reward(self.progress, current, crossed,
                                  lap_finished, FIXED_DT, crashed=crashed)
        self.progress = current

        terminated = crashed
        truncated = self.steps >= MAX_STEPS and not terminated
        info = {"laps": self.car.laps, "progress": current, "crashed": crashed}
        return self._observe(), float(reward), terminated, truncated, info


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = RacingEnv()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=42)
    print("Gymnasium checks passed. Starting observation", obs)
    for _ in range(MAX_STEPS):
        obs, reward, terminated, truncated, info = env.step([1.0, 0.0])
        if env.steps == 1:
            print("Normalized speed after one step", obs[-1])
        if terminated or truncated:
            print("Stopped after", env.steps, "steps", info)
            break
    env.close()
