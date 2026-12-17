"""V2.2 experiment shared by PPO and neuroevolution."""
import argparse
from dataclasses import asdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

import configs as cfg
from car import Car
from layouts import TrackSettings, build_layout, time_limit
from main import update_population
from neural_network import NeuralNetwork, NeuralNetworkBatch
from physics import STANDARD
from ppo_driver import DriverEnv, ROOT, restore, _write_checkpoint
from ppo_evaluation import DEVELOPMENT_STARTS, deterministic_driver

TRAIN_TRACKS = ("figure_eight", "orlando_speedway", "lime_rock", "road_atlanta")
VALIDATION_TRACK = "laguna_seca"
TEST_TRACKS = ("watkins_glen", "road_america")
TEST_STARTS = tuple((angle, offset) for angle in (-4, -2, 2, 4)
                    for offset in (-12, -6, 0, 6, 12))
METHODS = ("ppo-finetuned", "ppo-lookahead", "evolution")
LABELS = {"ppo-finetuned": "PPO · Fine-tuned", "ppo-lookahead": "PPO · Look-ahead",
          "evolution": "Evolution", "baseline": "PPO · V2.1 baseline"}


def course(key):
    return TrackSettings(key) if key == "figure_eight" else TrackSettings.enlarged(key)


def place(car, angle, offset):
    heading = math.radians(car.angle)
    car.x += offset * math.sin(heading)
    car.y += offset * math.cos(heading)
    car.angle += angle
    car.previous_position = (car.x, car.y)


class CourseEnv(DriverEnv):
    def __init__(self, tracks, *, lookahead=False, vary_starts=False):
        self.courses = tuple(course(key) for key in tracks)
        self.lookahead, self.vary_starts = lookahead, vary_starts
        self.course_index = 0
        super().__init__(build_layout(self.courses[0]), max_steps=time_limit(self.courses[0]))
        self.track_cache = {0: self.track}
        if lookahead:
            self.observation_space = gym.spaces.Box(-1.0, 1.0, (len(cfg.SENSOR_ANGLES)+5,),
                                                     dtype=np.float32)

    def _observe(self):
        obs = super()._observe()
        if self.lookahead:
            # DriverEnv writes the next gate at the end. Move it ahead of the
            # following gate while keeping rays and speed at their old indices.
            obs[-4:-2] = obs[-2:]
            index = (self.car.next_checkpoint + 1) % len(self.track.checkpoints)
            (x, y), _ = self.track.gate_geometry[index]
            dx, dy = x-self.car.x, self.car.y-y
            angle = math.radians(self.car.angle)
            c, s = math.cos(angle), math.sin(angle)
            scale = max(300, math.hypot(dx, dy))
            obs[-2:] = (dx*c + dy*s)/scale, (dy*c - dx*s)/scale
        return obs

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.course_index = int(self.np_random.integers(len(self.courses)))
        spec = self.courses[self.course_index]
        if self.course_index not in self.track_cache:
            from track import Track
            self.track_cache[self.course_index] = Track(build_layout(spec))
        self.track = self.track_cache[self.course_index]
        self.max_steps = time_limit(spec)
        _, info = super().reset(options=options)
        if self.vary_starts:
            angle, offset = self.np_random.uniform((-5, -10), (5, 10))
            place(self.car, angle, offset)
            self.progress = self._progress()
        return self._observe(), info


def pose(car):
    return [round(v, 2) for v in (car.x, car.y, car.angle, car.speed)]


def evaluate(key, method, model, starts, *, replays=False):
    env = CourseEnv((key,), lookahead=method == "ppo-lookahead")
    evolutionary = method == "evolution"
    batch = NeuralNetworkBatch([model]) if evolutionary else None
    predict = None if evolutionary else deterministic_driver(model)
    rows, frames = [], None
    try:
        for index, (angle, offset) in enumerate(starts):
            env.reset()
            car = env.car
            place(car, angle, offset)
            if env.track.check_collision(car):
                raise ValueError(f"Invalid start on {key} at {(angle, offset)}")
            env.progress = env._progress()
            obs = env._observe()
            population = [(car, model)]
            record = replays and index == 0
            if record:
                frames = [pose(car)]
            two_laps = None
            outcome = "Time limit"
            for step in range(1, env.max_steps+1):
                if evolutionary:
                    stopped = car.speed == 0
                    _, alive = update_population(population, env.track, cfg.FIXED_DT, batch)
                    if not alive:
                        outcome = "Retired" if stopped and car.speed == 0 else "Crash"
                else:
                    obs, _, crashed, _, _ = env.step(predict(obs))
                    if crashed:
                        outcome = "Crash"
                if car.laps >= 2 and two_laps is None:
                    two_laps = step * cfg.FIXED_DT
                if record:
                    frames.append(pose(car))
                if outcome != "Time limit":
                    break
            gates = car.laps * len(env.track.checkpoints) + car.next_checkpoint
            rows.append(dict(track=key, method=method, angle=angle, lateral_offset=offset,
                             steps=step, seconds=round(step*cfg.FIXED_DT, 4), laps=car.laps,
                             gates=gates, progress=gates/len(env.track.checkpoints), outcome=outcome,
                             clean=car.laps >= 2 and outcome == "Time limit",
                             two_lap_s=two_laps))
    finally:
        env.close()
    return rows, frames


def rank(rows):
    clean = [row["two_lap_s"] for row in rows if row["clean"]]
    return (len(clean), median(row["progress"] for row in rows),
            sum(row["outcome"] == "Time limit" for row in rows),
            -median(clean) if clean else -math.inf)


def save_ppo(model, path):
    from io import BytesIO
    with BytesIO() as buffer:
        model.save(buffer)
        _write_checkpoint(path, buffer.getbuffer())


def train_ppo(method, output, budget, seed, source, rollout, *, warm_start=None, learning_rate=None):
    lookahead = method == "ppo-lookahead"
    env = CourseEnv(TRAIN_TRACKS, lookahead=lookahead, vary_starts=True)
    warm_start_steps = None
    options = dict(env=env, device="cpu", seed=seed, n_steps=rollout, batch_size=min(64, rollout))
    if lookahead:
        model = PPO("MlpPolicy", gamma=0.995, policy_kwargs=dict(log_std_init=-0.7), **options)
        with torch.no_grad():
            model.policy.action_net.bias[0] = 0.45
    else:
        model = PPO.load(warm_start, device="cpu") if warm_start else restore(source, "figure_eight")
        if warm_start and (getattr(model, "multitrack_settings", {}).get("method") != method
                           or model.observation_space.shape != env.observation_space.shape):
            raise ValueError("Warm start requires a compatible fine-tuned checkpoint.")
        if warm_start:
            warm_start_steps = model.num_timesteps
        fresh = PPO("MlpPolicy", gamma=model.gamma, policy_kwargs=model.policy_kwargs,
                    learning_rate=learning_rate if learning_rate is not None else model.lr_schedule(1.0),
                    **options)
        fresh.policy.load_state_dict(model.policy.state_dict())
        model = fresh
    model.multitrack_settings = dict(method=method, seed=seed,
                                     courses=[asdict(course(k)) for k in TRAIN_TRACKS],
                                     validation=VALIDATION_TRACK, physics=STANDARD.metadata(),
                                     warm_start_steps=warm_start_steps,
                                     learning_rate=model.lr_schedule(1.0))
    best = None
    try:
        for update in range(1, budget//rollout+1):
            model.learn(rollout, reset_num_timesteps=False)
            if update % 10 == 0 or model.num_timesteps == budget:
                rows, _ = evaluate(VALIDATION_TRACK, method, model, DEVELOPMENT_STARTS)
                best = select(best, rows, model.num_timesteps, output, ".zip",
                              lambda path: save_ppo(model, path))
                save_ppo(model, output / "latest.zip")
    finally:
        env.close()
    return model.num_timesteps


def select(best, rows, steps, output, suffix, save):
    score = rank(rows)
    selected = best is None or score > best
    if selected:
        save(output / ("selected" + suffix))
        (output / "selected.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
    append_rows(output / "validation.csv", [dict(training_steps=steps, selected=selected, **row)
                                            for row in rows])
    print(f"{output.name} | {steps:,} car steps | {score[:3]} | selected {selected}", flush=True)
    return score if selected else best


def append_rows(path, rows):
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not f.tell():
            writer.writeheader()
        writer.writerows(rows)


def evolve(output, budget, seed):
    from track import Track
    rng = np.random.default_rng(seed)
    size = 32
    brains = [NeuralNetwork(cfg.NETWORK_SHAPE, rng) for _ in range(size)]
    courses = [(spec, Track(build_layout(spec))) for spec in map(course, TRAIN_TRACKS)]
    best = None
    steps = 0
    generation = 0
    while steps < budget:
        scores = np.zeros((len(courses), size))
        batch = NeuralNetworkBatch(brains)
        for i, (spec, track) in enumerate(courses):
            # Within a generation every candidate sees the same start on each circuit.
            angle, offset = rng.uniform((-5, -10), (5, 10))
            cars = [Car(*track.starting_position, track.starting_angle, (100, 200, 200))
                    for _ in brains]
            for car in cars:
                place(car, angle, offset)
            population = list(zip(cars, brains))
            for _ in range(time_limit(spec)):
                active = [j for j, car in enumerate(cars) if car.alive]
                remaining = budget - steps
                if not active:
                    break
                if remaining < len(active):
                    # Account for every last action without ranking an uneven generation.
                    if remaining:
                        indices = active[:remaining]
                        spent, _ = update_population([population[j] for j in indices], track,
                                                      cfg.FIXED_DT,
                                                      NeuralNetworkBatch([brains[j] for j in indices]))
                        steps += spent
                    print(f"evolution | {steps:,} car steps | {generation} completed generations", flush=True)
                    return steps
                spent, _ = update_population(population, track, cfg.FIXED_DT, batch)
                steps += spent
            scores[i] = [car.fitness / (1000*len(track.checkpoints)) for car in cars]
        generation += 1
        # Give each circuit equal weight even when its gates and duration differ.
        order = np.argsort(-scores.mean(axis=0), kind="stable")
        leader = brains[order[0]]
        rows, _ = evaluate(VALIDATION_TRACK, "evolution", leader, DEVELOPMENT_STARTS)
        best = select(best, rows, steps, output, ".npz", leader.save)
        leader.save(output / "latest.npz")
        parents = [brains[j] for j in order[:8]]
        brains = [brain.copy() for brain in parents[:4]]
        for _ in range(size-6):
            child = parents[int(rng.integers(len(parents)))].copy()
            child.mutate(rng, cfg.MUTATION_RATE, cfg.MUTATION_STRENGTH)
            brains.append(child)
        brains.extend(NeuralNetwork(cfg.NETWORK_SHAPE, rng) for _ in range(2))
    return steps


def held_out(output, source, methods):
    models = {"baseline": restore(source, "figure_eight")}
    for method in methods:
        path = output / method / ("selected.npz" if method == "evolution" else "selected.zip")
        if not path.is_file():
            print(f"{method} had no completed validation checkpoint", flush=True)
            continue
        models[method] = NeuralNetwork.load(path) if method == "evolution" else PPO.load(path, device="cpu")
    replay, totals = [], []
    for key in TEST_TRACKS:
        layout = build_layout(course(key))
        runs = []
        for method, model in models.items():
            rows, frames = evaluate(key, method, model, ((0, 0), *TEST_STARTS), replays=True)
            preview, *scored = rows
            append_rows(output / "held_out.csv", scored)
            clean, progress, survived, _ = rank(scored)
            totals.append(dict(track=key, method=method, starts=len(scored), clean=clean,
                               median_progress=progress, mean_progress=mean(r["progress"] for r in scored),
                               survived=survived))
            runs.append(dict(preview, driver=LABELS[method], frames=frames))
            print(key, method, f"{clean}/{len(scored)} clean | {progress:.3f} median laps of progress",
                  flush=True)
        replay.append(dict(title=layout.title, outer=layout.OUTER_VERTICES, inner=layout.INNER_POLYGONS,
                           gates=layout.CHECKPOINTS, runs=runs))
    append_rows(output / "summary.csv", totals)
    template = (ROOT / "tracks/transfer_replay.html").read_text(encoding="utf-8")
    (output / "replay.html").write_text(template.replace("__REPLAY_DATA__", json.dumps(replay)),
                                       encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this experiment")
    parser.add_argument("--steps", type=int, default=204800, help="Simulator car steps per driver")
    parser.add_argument("--rollout", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", type=Path, default=ROOT / "results/figure_eight_ppo.zip")
    parser.add_argument("--warm-start", type=Path, help="Initialize from a selected multi-track PPO policy")
    parser.add_argument("--learning-rate", type=float, help="Constant learning rate for fine-tuned PPO")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if (args.warm_start or args.learning_rate is not None) and args.methods != ["ppo-finetuned"]:
        parser.error("Warm starts and learning-rate overrides require --methods ppo-finetuned.")
    if args.learning_rate is not None and not 0 < args.learning_rate <= 1:
        parser.error("Choose a finite learning rate greater than zero and at most one.")
    if args.steps < args.rollout or args.rollout < 2 or args.steps % args.rollout:
        parser.error("Use a positive whole number of rollouts of at least two steps.")
    if args.out.exists():
        parser.error("Choose a new output directory.")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    (args.out / "experiment.json").write_text(json.dumps(
        dict(seed=args.seed, steps_per_driver=args.steps, rollout=args.rollout,
             training=TRAIN_TRACKS, validation=VALIDATION_TRACK, test=TEST_TRACKS,
             test_starts=TEST_STARTS, methods=args.methods, source=args.source.name,
             warm_start=str(args.warm_start) if args.warm_start else None,
             learning_rate=args.learning_rate),
        indent=2), encoding="utf-8")
    for method in dict.fromkeys(args.methods):
        output = args.out / method
        output.mkdir()
        if method == "evolution":
            steps = evolve(output, args.steps, args.seed)
        else:
            steps = train_ppo(method, output, args.steps, args.seed, args.source, args.rollout,
                              warm_start=args.warm_start, learning_rate=args.learning_rate)
        if steps != args.steps:
            raise RuntimeError(f"{method} used {steps} of {args.steps} requested car steps")
        append_rows(args.out / "training_budget.csv", [dict(method=method, car_steps=steps)])
    held_out(args.out, args.source, args.methods)


if __name__ == "__main__":
    main()
