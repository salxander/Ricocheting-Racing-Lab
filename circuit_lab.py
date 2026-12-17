"""V2.3 generated circuits and V2.4 solo wall contact."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import pygame
import torch
from gymnasium import Env
from stable_baselines3 import PPO

import configs as cfg
from camera import Camera
from layouts import NEW_TRACKS, ReferenceDriver, TrackSettings, build_layout, time_limit
from multitrack import ROOT, pose, save_ppo, place
from neural_network import NeuralNetwork
from ppo_driver import DriverEnv
from ppo_evaluation import deterministic_driver, DEVELOPMENT_STARTS
from tracks.procedural import generate

TRAIN_SEEDS = tuple(range(100, 108))
VALIDATION_SEEDS = (200, 201)
TEST_SEEDS = (920, 921, 922, 923)
MODELS = ROOT / "models/figure_eight"
SOURCE = ROOT / "results/v22_1m_seed_42/ppo-finetuned/selected.zip"


class LabEnv(DriverEnv):
    def __init__(self, layouts, *, contact=False, random_start=False):
        self.layouts = tuple(layouts)
        self.random_start = random_start
        super().__init__(self.layouts[0], max_steps=self.layouts[0].max_steps,
                         recoverable_walls=contact)
        from track import Track
        self.tracks = tuple(Track(layout) for layout in self.layouts)

    def reset(self, *, seed=None, options=None):
        Env.reset(self, seed=seed)
        index = int(self.np_random.integers(len(self.layouts))) if len(self.layouts) > 1 else 0
        self.track, self.max_steps = self.tracks[index], self.layouts[index].max_steps
        self.reference_lap = getattr(self.layouts[index], "reference_lap", None)
        obs, info = super().reset(options=options)
        if self.random_start:
            place(self.car, *self.np_random.uniform((-5, -10), (5, 10)))
            self.progress = self._progress()
            obs = self._observe()
        return obs, info

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        if self.random_start:
            # In the racing experiment, time and lost momentum are the
            # cost of contact. Pay for quicker laps however they are driven.
            hit = info.get("contact")
            if hit:
                reward += cfg.COLLISION_PENALTY * min(1., hit["impact_speed"] / self.physics.max_speed)
            if self.car.lap_time == 0 and self.reference_lap:
                reward += 25 * max(-1., min(1., 1-self.car.last_lap_time/self.reference_lap))
        return obs, reward, done, timeout, info


def measure(layout, contact, predictors, starts):
    rows, replays = [], []
    for label, controller in predictors.items():
        env = LabEnv([layout], contact=contact)
        try:
            for i, start in enumerate(starts):
                env.reset()
                place(env.car, *start)
                if env.track.check_collision(env.car):
                    raise ValueError(f"Invalid start on {layout.title}")
                env.progress = env._progress()
                obs = env._observe()
                frames = [pose(env.car)] if i == 0 else None
                count = 0
                loss = 0.
                first_contact = finish = None
                while True:
                    obs, _, crashed, timed_out, info = env.step(controller(obs, env.car))
                    hit = info.get("contact")
                    if hit:
                        count += int(hit['new_contact'])
                        loss += hit["energy_lost"]
                        if first_contact is None:
                            first_contact = env.steps * cfg.FIXED_DT
                    if env.car.laps >= 2 and finish is None:
                        finish = env.steps * cfg.FIXED_DT
                    if frames is not None:
                        frames.append(pose(env.car))
                    if crashed or timed_out:
                        break
                row = dict(track=layout.title, circuit_seed=getattr(layout, "seed", None),
                           walls="contact" if contact else "terminate", driver=label,
                           heading_offset=start[0], lateral_offset=start[1], steps=env.steps,
                           seconds=env.steps * cfg.FIXED_DT, laps=env.car.laps,
                           gates=env.car.laps*len(layout.CHECKPOINTS) + env.car.next_checkpoint,
                           contacts=count, energy_lost=round(loss, 3), first_contact_s=first_contact,
                           two_lap_s=finish, outcome="Crash" if crashed else "Time limit",
                           clean=finish is not None and timed_out and count == 0,
                           finished=finish is not None)
                rows.append(row)
                if frames is not None:
                    replays.append(dict(row, frames=frames))
        finally:
            env.close()
    return rows, replays


def actor(model):
    predict = deterministic_driver(model)
    return lambda obs, car: predict(obs)


def evolution(path):
    brain = NeuralNetwork.load(path)
    return lambda obs, car: brain.forward(obs[:-2])


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(out, source, seeds, *, new_model=None):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    predictors = {"Fine-tuned PPO": actor(PPO.load(source, device="cpu"))}
    if new_model:
        predictors["Contact-trained PPO"] = actor(PPO.load(new_model, device="cpu"))
    else:
        predictors["Evolution fitness"] = evolution(MODELS / "fitness_model.npz")
        predictors["Evolution fastest lap"] = evolution(MODELS / "fastest_lap_model.npz")
    rows, replay = [], []
    for seed in seeds:
        layout = generate(seed)
        ref = ReferenceDriver(layout)
        drivers = dict(predictors, Reference=lambda obs, car: ref.action(car))
        for contact in (False, True):
            results, frames = measure(layout, contact, drivers, DEVELOPMENT_STARTS)
            rows.extend(results)
            title = f'{layout.title} · {"Recoverable contact" if contact else "Crash ends attempt"}'
            replay.append(dict(title=title, outer=layout.OUTER_VERTICES,
                               inner=layout.INNER_POLYGONS, gates=layout.CHECKPOINTS, runs=frames))
            print(title, {name: sum(r["finished"] for r in results if r["driver"] == name)
                          for name in drivers}, flush=True)
    out.mkdir(parents=True)
    table(out / "results.csv", rows)
    template = (ROOT / "tracks/transfer_replay.html").read_text(encoding="utf-8").replace(
        "Standing starts · The reference driver uses the centerline and braking distance. Red marks a crash.",
        "Standing starts · The circuit selector switches between crash and recoverable-contact rules.")
    (out / "replay.html").write_text(template.replace("__REPLAY_DATA__", json.dumps(replay)),
                                     encoding="utf-8")


def train(out, source, steps, *, contact=True):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    env = LabEnv([generate(seed) for seed in TRAIN_SEEDS], contact=contact, random_start=True)
    valid = [generate(seed) for seed in VALIDATION_SEEDS]
    warm = PPO.load(source, device="cpu")
    if warm.observation_space.shape != env.observation_space.shape:
        raise ValueError("Pilot needs a PPO checkpoint with 15 inputs.")
    model = PPO("MlpPolicy", env, device="cpu", seed=42, learning_rate=0.0001,
                n_steps=2048, gamma=warm.gamma, policy_kwargs=warm.policy_kwargs)
    model.policy.load_state_dict(warm.policy.state_dict())
    model.contact_training = dict(version=1, track_seeds=TRAIN_SEEDS, validation=VALIDATION_SEEDS,
                                  source_steps=warm.num_timesteps, walls="contact" if contact else "terminate")
    out.mkdir(parents=True)
    logs, best = [], None
    try:
        for offset in range(0, steps, 2048):
            model.learn(2048, reset_num_timesteps=False)
            if model.num_timesteps % 20480 and offset + 2048 != steps:
                continue
            checks = []
            for layout in valid:
                results, _ = measure(layout, contact, {"PPO": actor(model)}, ((0, 0),))
                checks.extend(results)
            score = (sum(r["finished"] for r in checks),
                     -sum(r["two_lap_s"] or 999 for r in checks),
                     median(r["gates"] for r in checks),
                     -sum(r["energy_lost"] for r in checks))
            selected = best is None or score > best
            logs.extend(dict(training_steps=model.num_timesteps, selected=selected, **row)
                        for row in checks)
            if selected:
                best = score
                save_ppo(model, out / "selected.zip")
            save_ppo(model, out / "latest.zip")
            print(model.num_timesteps, score, "selected" if selected else "", flush=True)
    finally:
        env.close()
    table(out / "validation.csv", logs)


def drive_window(layout, contact, model, planner=None):
    pygame.init()
    env = LabEnv([layout], contact=contact)
    try:
        screen = pygame.display.set_mode((1000, 700), pygame.RESIZABLE)
        clock = pygame.time.Clock()
        paused, follow = False, True
        obs, _ = env.reset()
        predict = planner if planner is not None else actor(model) if model else None
        hits = 0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        obs, _ = env.reset()
                        hits, paused = 0, False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        follow = not follow
            if not paused:
                keys = pygame.key.get_pressed()
                action = predict(obs, env.car) if predict else (
                    int(keys[pygame.K_w])-int(keys[pygame.K_s]), int(keys[pygame.K_a])-int(keys[pygame.K_d]))
                obs, _, crashed, timeout, info = env.step(action)
                hits += int(bool(info.get('contact') and info['contact']['new_contact']))
                paused = crashed or timeout
            camera = Camera.for_track(env.track, screen.get_size(), env.car if follow else None)
            camera.draw(screen, env.track, env.car, [])
            pygame.display.set_caption(f"{layout.title} | {env.car.ground_speed(cfg.FIXED_DT):.0f} px/s | Laps {env.car.laps} | "
                                       f"Contacts {hits} | R restart   C camera   Space pause")
            pygame.display.flip()
            clock.tick(cfg.FPS)
    finally:
        env.close()
        pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    watch = modes.add_parser("drive")
    choice = watch.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int)
    choice.add_argument("--track", choices=NEW_TRACKS)
    watch.add_argument("--crash-rules", action="store_true")
    driver = watch.add_mutually_exclusive_group()
    driver.add_argument("--model", type=Path)
    driver.add_argument("--planner", choices=("clean", "contact"))
    watch.add_argument("--robust-contact", action="store_true",
                       help="Screen the contact plan across multiple rolling starts")
    bench = modes.add_parser("benchmark")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--source", type=Path, default=SOURCE)
    bench.add_argument("--new-model", type=Path)
    bench.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS)
    pilot = modes.add_parser("train")
    pilot.add_argument("--out", type=Path, required=True)
    pilot.add_argument("--source", type=Path, default=SOURCE)
    pilot.add_argument("--crash-rules", action="store_true")
    pilot.add_argument("--steps", type=int, default=204800)
    corner = modes.add_parser("corner", help="Compare clean and wall-assisted lines through one corner")
    corner.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        if args.mode == "drive":
            if args.robust_contact and args.planner != "contact":
                parser.error("--robust-contact requires --planner contact.")
            if args.track:
                from types import SimpleNamespace
                spec = TrackSettings.enlarged(args.track)
                layout = SimpleNamespace(**vars(build_layout(spec)), max_steps=time_limit(spec))
            else:
                layout = generate(args.seed if args.seed is not None else TEST_SEEDS[0])
            contact = not args.crash_rules
            planner = None
            if args.planner:
                from line_driver import LineDriver
                from line_search import evolve
                contact = args.planner == "contact"
                if contact and args.crash_rules:
                    parser.error("The contact planner requires recoverable walls.")
                planner = LineDriver(
                    layout, evolve(layout, contact, robust_contact=args.robust_contact)
                )
            drive_window(layout, contact, PPO.load(args.model, device="cpu") if args.model else None,
                         planner=planner)
        elif args.mode == "benchmark":
            benchmark(args.out, args.source, args.seeds, new_model=args.new_model)
        elif args.mode == "corner":
            from contact_corner import run_corner
            run_corner(args.out)
        else:
            if args.steps < 2048 or args.steps % 2048:
                parser.error("Use a positive multiple of 2048 training steps.")
            train(args.out, args.source, args.steps, contact=not args.crash_rules)
    except (OSError, ValueError) as error:
        parser.error(str(error))
