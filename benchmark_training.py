"""Time the training display and simulation without touching existing runs."""
import io
import os
import random
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import configs as cfg
from main import create_population, update_population
from neural_network import NeuralNetworkBatch
from ppo_driver import DriverEnv, train
from track import Track
from tracks import figure_eight
from training_view import TrainingView


def time_ppo(folder):
    draws = []
    original = TrainingView.draw

    def record(view, now, paused):
        draws.append(perf_counter())
        original(view, now, paused)

    with redirect_stdout(io.StringIO()), patch.object(TrainingView, "draw", record):
        train("figure_eight", folder / "warmup.zip", 64, seed=42, rollout=64)
        start = perf_counter()
        train("figure_eight", folder / "driver.zip", 4 * 2048, seed=42, screens=4)
        elapsed = perf_counter() - start
    gaps = np.diff(draws) * 1000
    print(f"Four PPO updates in {elapsed:.3f} s at {1000/gaps.mean():.2f} redraws/s")
    print(f"Frame gaps in ms   median {np.median(gaps):.2f}   "
          f"p95 {np.percentile(gaps, 95):.2f}   max {max(gaps):.2f}   "
          f"over 100 ms {sum(gaps > 100)}")


def time_simulation():
    env = DriverEnv(figure_eight)
    try:
        env.reset(seed=42)
        start = perf_counter()
        for _ in range(10_000):
            env._observe()
        print(f"10,000 PPO observations in {perf_counter()-start:.3f} s")
    finally:
        env.close()

    random.seed(42)
    track = Track(figure_eight)
    population = create_population(track, np.random.default_rng(42))
    batch = NeuralNetworkBatch([brain for _, brain in population])
    count = 0
    start = perf_counter()
    for _ in range(cfg.MAX_STEPS):
        evaluated, alive = update_population(population, track, cfg.FIXED_DT, batch)
        count += evaluated
        if not alive:
            break
    elapsed = perf_counter() - start
    print(f"Generation 1   {count:,} driver evaluations in {elapsed:.3f} s   "
          f"{count/elapsed:,.0f} evaluations/s")


if __name__ == "__main__":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        time_ppo(Path(tmp))
    time_simulation()
