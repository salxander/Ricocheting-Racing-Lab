"""Measure fresh evolution or retest a saved driver without touching training saves."""
import argparse
import csv
import random
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

import configs as cfg
from car import Car
from main import create_population, create_next_generation, update_population
from neural_network import NeuralNetwork, NeuralNetworkBatch
from track import Track
from tracks import figure_eight, oval


def simulate(track, population):
    batch = NeuralNetworkBatch([brain for _, brain in population])
    for step in range(1, cfg.MAX_STEPS + 1):
        _, alive = update_population(population, track, cfg.FIXED_DT, batch)
        if not alive:
            break
    return step


def evaluate(track, brain):
    rows = []
    for angle, dy in product((0, -5, 5, -3, 3), (0, -10, 10)):
        x, y = track.starting_position
        car = Car(x, y + dy, track.starting_angle + angle, (0, 255, 0))
        if track.check_collision(car):
            raise ValueError("Invalid start")
        steps = simulate(track, [(car, brain)])
        rows.append(dict(angle_deg=angle, offset_y=dy, steps=steps, laps=car.laps,
                         gates=car.laps * len(track.checkpoints) + car.next_checkpoint,
                         survived=car.alive, clean_two=car.alive and car.laps >= 2,
                         best_lap=car.best_lap, fitness=car.fitness))
    return rows


def evolve(track, seed, count, snapshots):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    population = create_population(track, rng)
    for generation in range(1, count + 1):
        simulate(track, population)
        population.sort(key=lambda pair: pair[0].fitness, reverse=True)
        cars = [car for car, _ in population]
        if snapshots and generation in {1, 5, 10, 20, 30, 40, 50, count}:
            population[0][1].save(snapshots / f"gen{generation}.npz")
        yield dict(generation=generation, best_fitness=cars[0].fitness,
                   median_fitness=median(c.fitness for c in cars),
                   survived=sum(c.alive for c in cars),
                   one_lap=sum(c.laps >= 1 for c in cars),
                   clean_two=sum(c.alive and c.laps >= 2 for c in cars),
                   fastest_lap=min((c.best_lap for c in cars if c.best_lap), default=None))
        population = create_next_generation(population, track, rng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["figure_eight", "oval"], default="figure_eight")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=58)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, help="New folder for generation leaders")
    args = parser.parse_args()
    if args.generations < 1 or (args.model and args.snapshots):
        parser.error("Use positive generations and save snapshots only during evolution.")
    track = Track(figure_eight if args.track == "figure_eight" else oval)
    if args.snapshots:
        args.snapshots.mkdir(parents=True)
    rows = (evaluate(track, NeuralNetwork.load(args.model)) if args.model else
            evolve(track, args.seed, args.generations, args.snapshots))
    with args.out.open("x", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
