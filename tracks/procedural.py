"""Seeded closed circuits validated with the standard car."""
from functools import lru_cache
import math

import numpy as np

from configs import FIXED_DT, MAX_STEPS
from layouts import ReferenceDriver, validate_walls
from racing_env import RacingEnv
from tracks.circuits import circuit


def make_candidate(rng, seed):
    angles = np.linspace(0, 2*math.pi, 18, endpoint=False)
    phases = rng.uniform(0, 2*math.pi, 3)
    amplitudes = rng.uniform([.05, .03, .015], [.16, .12, .07])
    radius = 1 + sum(a*np.cos(n*angles+p)
                     for n, (a, p) in enumerate(zip(amplitudes, phases), start=2))
    x_scale = rng.uniform(660, 880)
    y_scale = rng.uniform(510, 710)
    points = np.column_stack((x_scale * radius * np.cos(angles),
                              y_scale * radius * np.sin(angles)))
    if rng.integers(2):
        points = points[::-1]
    return circuit(f"generated_{seed}", f"Generated circuit · {seed}", points, 140, 14)


def reference_check(layout):
    driver = ReferenceDriver(layout)
    steps = max(MAX_STEPS, math.ceil(3 * driver.estimated_lap / FIXED_DT))
    env = RacingEnv(layout, max_steps=steps)
    try:
        env.reset()
        if env.track.check_collision(env.car):
            return None
        while True:
            _, _, crashed, timeout, _ = env.step(driver.action(env.car))
            if crashed or timeout:
                return (steps, env.car.best_lap) if timeout and env.car.laps >= 2 else None
    finally:
        env.close()


@lru_cache(maxsize=24)
def generate(seed):
    """Regenerate the same accepted layout from a seed and this generator version."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Circuit seed must be an integer from 0 to 4294967295.")
    rng = np.random.default_rng(seed)
    for attempt in range(1, 25):
        layout = make_candidate(rng, seed)
        try:
            validate_walls(layout)
        except ValueError:
            continue
        verified = reference_check(layout)
        if verified is not None:
            layout.max_steps, layout.reference_lap = verified
            layout.seed = seed
            layout.generation_attempt = attempt
            layout.generator_version = 1
            return layout
    raise ValueError(f"Seed {seed} did not yield a validated circuit in 24 attempts.")
