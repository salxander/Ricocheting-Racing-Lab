"""Lesson 5.1. Run python racing_env.py to drive straight without a window."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from car import Car
from configs import ACTIVE_TRACK, COLLISION_PENALTY, FIXED_DT, MAX_SPEED, MAX_STEPS, SENSOR_ANGLES, SENSOR_LENGTH
from geometry import sensor_distances
from reward_experiment import calculate_reward
from track import Track
from physics import STANDARD
from wall_contact import DEFAULT_COLLISION, WallContact


class RacingEnv(gym.Env):
    def __init__(self, track_data=ACTIVE_TRACK, *, physics=STANDARD, max_steps=MAX_STEPS,
                 recoverable_walls=False, collision=DEFAULT_COLLISION):
        super().__init__()
        self.physics = physics
        self.max_steps = max_steps
        self.recoverable_walls = recoverable_walls
        self.collision = collision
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
        readings[len(SENSOR_ANGLES)] = min(self.car.speed / MAX_SPEED, 1.0)
        return readings

    def _progress(self):
        # The original fitness awards 1000 points per checkpoint.
        return self.car.calculate_fitness(self.track.checkpoints, self.track.gate_geometry) / 1000.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.car = Car(*self.track.starting_position,
                       self.track.starting_angle, (0, 255, 0), self.physics)
        self.steps = 0
        if self.recoverable_walls:
            self.wall_contact = WallContact(self.track, self.collision)
        self.progress = self._progress()
        return self._observe(), {}

    def step(self, action):
        throttle, steering = map(float, action)
        if self.recoverable_walls:
            contact = self.wall_contact.step(self.car, throttle, steering, FIXED_DT)
            crashed = False
        else:
            self.car.update(throttle, steering, FIXED_DT)
            crashed = bool(self.track.check_collision(self.car))
            contact = None
        self.steps += 1

        crossed = False
        if not crashed:
            path = self.wall_contact.path if contact else None
            crossed = self.car.check_checkpoint(self.track.checkpoints, path)
        lap_finished = crossed and self.car.next_checkpoint == 0

        # A crash ends this attempt without credit for crossing a wall.
        current = self.progress if crashed or (contact and not crossed) else self._progress()
        reward = calculate_reward(self.progress, current, crossed,
                                  lap_finished, FIXED_DT, crashed=crashed)
        if contact is not None:
            # Scale the existing crash penalty by normal impact speed.
            reward -= COLLISION_PENALTY * min(1.0, contact["impact_speed"] / self.physics.max_speed)
        self.progress = current

        terminated = crashed
        truncated = self.steps >= self.max_steps and not terminated
        info = {"laps": self.car.laps, "progress": current, "crashed": crashed}
        if self.recoverable_walls:
            info["contact"] = contact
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
