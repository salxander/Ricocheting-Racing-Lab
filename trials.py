"""Frozen-policy and manual attempts shared by the tuner and benchmarks."""
import json
from pathlib import Path

import configs as cfg
from layouts import build_layout, time_limit, ReferenceDriver
from main import update_population
from neural_network import NeuralNetwork, NeuralNetworkBatch
from ppo_driver import DriverEnv, restore
from ppo_evaluation import deterministic_driver

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models/figure_eight"
NAMES = {"ppo": "PPO", "fitness": "Evolution · Fitness leader",
         "fastest": "Evolution · Fastest lap", "reference": "Reference", "manual": "Manual"}


def add_models(parser):
    parser.add_argument("--ppo", type=Path, default=ROOT / "results/figure_eight_ppo.zip")
    parser.add_argument("--fitness", type=Path, default=MODELS / "fitness_model.npz")
    parser.add_argument("--fastest", type=Path, default=MODELS / "fastest_lap_model.npz")


def load_driver(args, driver):
    if driver == "ppo":
        return restore(args.ppo, "figure_eight")
    if driver in ("fitness", "fastest"):
        brain = NeuralNetwork.load(getattr(args, driver))
        if brain.layer_sizes[0] != len(cfg.SENSOR_ANGLES) + 1 or brain.layer_sizes[-1] != 2:
            raise ValueError("Evolution checkpoint has incompatible inputs or controls")
        return brain
    return None


class Attempt:
    def __init__(self, setup, driver, model=None, angle=0, dy=0):
        self.setup, self.driver = setup, driver
        layout = build_layout(setup.track)
        self.limit = time_limit(setup.track)
        self.env = DriverEnv(layout, physics=setup.car, max_steps=self.limit)
        self.env.reset()
        self.track, self.car = self.env.track, self.env.car
        self.car.angle += angle
        self.car.y += dy
        self.car.previous_position = (self.car.x, self.car.y)
        if self.track.check_collision(self.car):
            raise ValueError("Car hits a wall at the start. Increase road width or reduce car size.")
        self.env.progress = self.env._progress()
        self.obs = self.env._observe()
        self.speed_scale = None
        self.population = None
        if driver == "reference":
            if not hasattr(layout, "centerline"):
                raise ValueError("Choose a spline circuit for the reference driver")
            self.reference = ReferenceDriver(layout, setup.car)
        elif driver == "ppo":
            self.predict = deterministic_driver(model)
            self.speed_scale = model.race_settings["MAX_SPEED"]
        elif driver in ("fitness", "fastest"):
            self.population = [(self.car, model)]
            self.batch = NeuralNetworkBatch([model])
            self.speed_scale = model.training_physics.max_speed
        elif driver != "manual":
            raise ValueError("Unknown driver")
        self.outcome = None
        self.steps = self.braking = self.overspeed = 0
        self.total_speed = self.peak = 0.0
        self.laps = []

    def step(self, manual=(0, 0)):
        if self.outcome:
            return
        car = self.car
        self.steps += 1
        if self.population:
            stopped = car.speed == 0
            _, alive = update_population(self.population, self.track, cfg.FIXED_DT, self.batch,
                                         speed_scale=self.speed_scale)
            if not alive:
                self.outcome = "Retired at rest" if stopped and car.speed == 0 else "Crash"
        else:
            if self.driver == "reference":
                action = self.reference.action(car)
            elif self.driver == "manual":
                action = manual
            else:
                action = self.predict(self.obs)
            self.obs, _, crashed, _, _ = self.env.step(action)
            if crashed:
                self.outcome = "Crash"
        if self.steps >= self.limit and not self.outcome:
            self.outcome = "Time limit"
        if self.outcome == "Crash":
            car.alive = False
        self.braking += car.controls[0] < 0
        if self.speed_scale and car.speed > self.speed_scale:
            self.overspeed += 1
        self.total_speed += car.speed
        self.peak = max(self.peak, car.speed)
        if car.laps > len(self.laps):
            self.laps.append(round(car.last_lap_time, 4))

    def pose(self):
        return [round(v, 2) for v in (self.car.x, self.car.y, self.car.angle, self.car.speed)]

    def metrics(self):
        car = self.car
        count = len(self.track.checkpoints)
        gates = car.laps * count + car.next_checkpoint
        return dict(steps=self.steps, seconds=round(self.steps * cfg.FIXED_DT, 3),
                    laps=car.laps, gates=gates, gates_per_lap=count, outcome=self.outcome,
                    limit_s=round(self.limit * cfg.FIXED_DT, 3),
                    lap_progress=round(gates / count, 5),
                    mean_speed=round(self.total_speed / self.steps, 2),
                    peak_speed=round(self.peak, 2), braking_pct=round(100*self.braking/self.steps, 2),
                    above_training_speed_steps=self.overspeed,
                    crash_x=round(car.x, 2) if self.outcome == "Crash" else None,
                    crash_y=round(car.y, 2) if self.outcome == "Crash" else None,
                    lap_times_s=json.dumps(self.laps))
