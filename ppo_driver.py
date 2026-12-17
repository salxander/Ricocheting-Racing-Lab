"""PPO racing driver. Run python main.py --help for commands."""
import argparse
import csv
import math
import random
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import configs as cfg
from ppo_evaluation import (
    DEVELOPMENT_STARTS, EVAL_INTERVAL, deterministic_driver, episode, rank, summarize,
)
from racing_env import RacingEnv
from layouts import TRACKS, NEW_TRACKS, Setup, TrackSettings, build_layout, time_limit
from physics import STANDARD


ROOT = Path(__file__).resolve().parent
ROLLING_SPEEDS = (300, 550)


class DriverEnv(RacingEnv):
    """Add the next gate in the car's frame to disambiguate the crossing."""

    def __init__(self, track, rolling_starts=False, **simulation):
        super().__init__(track, **simulation)
        self.rolling_starts = rolling_starts
        self.on_step = None
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, (len(cfg.SENSOR_ANGLES) + 3,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.rolling_starts and self.np_random.random() < 0.5:
            self.car.speed = self.np_random.uniform(*ROLLING_SPEEDS)
            obs[len(cfg.SENSOR_ANGLES)] = self.car.speed / cfg.MAX_SPEED
        return obs, info

    def step(self, action):
        result = super().step(action)
        if self.on_step is not None:
            self.on_step(self, result[2], result[3])
        return result

    def _observe(self):
        car = self.car
        (x, y), _ = self.track.gate_geometry[car.next_checkpoint]
        dx, dy = x - car.x, car.y - y
        angle = math.radians(car.angle)
        c, s = math.cos(angle), math.sin(angle)
        scale = max(300, math.hypot(dx, dy))
        obs = super()._observe()
        obs[-2] = (dx*c + dy*s) / scale
        obs[-1] = (dy*c - dx*s) / scale
        return obs


def settings(track):
    keys = ("FIXED_DT", "MAX_STEPS", "SENSOR_ANGLES", "SENSOR_LENGTH",
            "MAX_SPEED", "ACCELERATION", "BRAKE_POWER", "FRICTION",
            "WHEELBASE", "MAX_STEERING_ANGLE", "MAX_LATERAL_ACCELERATION",
            "CAR_WIDTH", "CAR_HEIGHT", "PROGRESS_REWARD", "CHECKPOINT_REWARD",
            "LAP_REWARD", "TIME_PENALTY", "COLLISION_PENALTY")
    layout = TRACKS[track]
    return dict(track=track, version=1, geometry=repr((layout.OUTER_VERTICES,
                layout.INNER_POLYGONS, layout.CHECKPOINTS, layout.STARTING_ANGLE)),
                **{key: getattr(cfg, key) for key in keys})


def save(model, env, *paths):
    # Save after an optimizer update, never halfway through a rollout.
    model.race_state = dict(
        car={k: v for k, v in vars(env.car).items() if k not in ("surface", "physics", "controls")},
        steps=env.steps, progress=env.progress, python=random.getstate(),
        numpy=np.random.get_state(), torch=torch.get_rng_state(),
        gym=env.np_random.bit_generator.state,
    )
    # A single update can win both benchmarks. Serialize the same state once.
    with BytesIO() as checkpoint:
        model.save(checkpoint)
        with checkpoint.getbuffer() as data:
            for path in paths:
                _write_checkpoint(path, data)


def _write_checkpoint(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.zip")
    pending.write_bytes(data)
    # On Windows a scanner can briefly lock a recently saved ZIP.
    for attempt in range(7):
        try:
            pending.replace(path)
            break
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.05 * 2**attempt)


def restore(path, track, env=None):
    if env is not None:
        if env.physics != STANDARD or env.max_steps != cfg.MAX_STEPS or env.recoverable_walls:
            raise ValueError("Resume requires the original car and time limit.")
        if env.track.layout is not TRACKS[track]:
            raise ValueError("Resume requires the original layout.")
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first.")
    vec = DummyVecEnv([lambda: env]) if env is not None else None
    model = PPO.load(path, env=vec, device="cpu", force_reset=False)
    if getattr(model, "race_settings", None) != settings(track):
        raise ValueError("Track or simulation settings changed. Select a matching checkpoint.")
    if env is not None:
        state = model.race_state
        # Legacy policies (including demo.zip) always trained from rest.
        speeds = getattr(model, "rolling_speeds", None)
        if speeds is not None and tuple(speeds) != ROLLING_SPEEDS:
            raise ValueError("Rolling start speed range changed since training.")
        env.rolling_starts = speeds is not None
        vec.reset()
        vars(env.car).update(state["car"])
        env.steps, env.progress = state["steps"], state["progress"]
        env.np_random.bit_generator.state = state["gym"]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        np.testing.assert_array_equal(env._observe(), model._last_obs[0])
    return model


def drive(model, track, watch=False, viewer=None, *, setup=None):
    if setup:
        env = DriverEnv(build_layout(setup.track), physics=setup.car, max_steps=time_limit(setup.track))
    else:
        env = DriverEnv(TRACKS[track])
    if viewer:
        env.on_step = viewer.evaluation_step
    if watch:
        import pygame
        from camera import Camera
        pygame.display.init()
        screen = pygame.display.set_mode((cfg.SCREEN_WIDTH, cfg.SCREEN_HEIGHT))
        clock = pygame.time.Clock()
        follow = False
    try:
        obs, _ = env.reset()
        if setup and env.track.check_collision(env.car):
            raise ValueError("Car hits a wall at the start")
        overspeed = 0
        total = 0.0
        predict = deterministic_driver(model)
        while True:
            action = predict(obs)
            obs, reward, done, timeout, info = env.step(action)
            if setup and env.car.speed > cfg.MAX_SPEED:
                overspeed += 1
            total += reward
            if watch:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        return None
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                        follow = not follow
                if setup or follow:
                    camera = Camera.for_track(env.track, screen.get_size(), env.car if follow else None)
                    camera.draw(screen, env.track, env.car, [])
                else:
                    env.track.draw(screen)
                    env.car.draw(screen)
                pygame.display.set_caption(
                    f"PPO | {track} | Lap {info['laps'] + 1} | "
                    f"Gate {env.car.next_checkpoint + 1} | Return {total:.2f}"
                )
                pygame.display.flip()
                clock.tick(cfg.FPS)
            if done or timeout:
                if setup:
                    info["above_training_speed_steps"] = overspeed
                return dict(reward=round(total, 5), steps=env.steps, **info)
    finally:
        env.close()
        if watch:
            pygame.display.quit()


def evaluate_reliability(model, track, viewer=None):
    env = DriverEnv(TRACKS[track])
    if viewer:
        env.on_step = viewer.validation_step
    try:
        return summarize([episode(model, env, angle, dy)
                          for angle, dy in DEVELOPMENT_STARTS])
    finally:
        env.close()


def log_update(path, model, track, score, metrics, selected):
    row = dict(
        steps=model.num_timesteps, update=model.num_timesteps // model.n_steps,
        seed=model.seed, track=track, rolling_speeds=getattr(model, "rolling_speeds", None),
        reward=score["reward"], best_reward=model.best_reward, laps=score["laps"],
        progress=score["progress"], crashed=score["crashed"],
        eval_starts=DEVELOPMENT_STARTS if metrics else None,
        eval_max_steps=cfg.MAX_STEPS, eval_throttle_limit=0,
        successes=None, median_gates=None, crashes=None, median_two_lap_s=None,
        selected_reliable=selected,
    )
    if metrics:
        row.update(metrics)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def train(track, path, steps, seed=None, resume=False, rollout=2048, rolling_starts=False,
          screens=0):
    best_path = path.with_suffix(".best.zip")
    reliable_path = path.with_suffix(".reliable.zip")
    history = (path.with_name("training_history.csv") if path.stem == "ppo"
               else path.with_suffix(".training_history.csv"))
    env = DriverEnv(TRACKS[track], rolling_starts)
    viewer = None
    try:
        if resume:
            model = restore(path, track, env)
            if seed is not None and seed != model.seed:
                raise ValueError("Resume uses the checkpoint seed.")
            if rolling_starts and not env.rolling_starts:
                raise ValueError("Resume uses the checkpoint start mode.")
        else:
            if any(p.exists() for p in (path, best_path, reliable_path, history)):
                raise FileExistsError("Use resume or choose a new --model path.")
            model = PPO("MlpPolicy", DummyVecEnv([lambda: env]), device="cpu",
                        seed=42 if seed is None else seed, n_steps=rollout,
                        batch_size=min(64, rollout), gamma=0.995,
                        policy_kwargs=dict(log_std_init=-0.7))
            # Overcome the stronger brake force during early exploration.
            with torch.no_grad():
                model.policy.action_net.bias[0] = 0.45
            model.race_settings = settings(track)
            model.rolling_speeds = list(ROLLING_SPEEDS) if rolling_starts else None
            model.best_reward = -math.inf
        target = model.num_timesteps + steps
        if screens:
            from training_view import TrainingView
            print(f"Training checkpoint: {path}", flush=True)
            viewer = TrainingView(env.track, screens, model.num_timesteps, target, model.n_steps)
            env.on_step = viewer.training_step

        def run_updates():
            best = getattr(model, "best_reliability", None)
            while model.num_timesteps < target:
                model.learn(total_timesteps=model.n_steps, reset_num_timesteps=False)
                score = drive(model, track, viewer=viewer)
                if viewer:
                    viewer.finish_evaluation(score)
                metrics = None
                selected = False
                if (model.num_timesteps // model.n_steps) % EVAL_INTERVAL == 0:
                    metrics = evaluate_reliability(model, track, viewer)
                    selected = best is None or rank(metrics) > rank(best)
                    if selected:
                        model.best_reliability = best = metrics
                    print(f"Unassisted | {metrics} | new reliable {selected}", flush=True)
                improved = score["reward"] > model.best_reward
                destinations = []
                if improved:
                    model.best_reward = score["reward"]
                    destinations.append(best_path)
                if selected:
                    destinations.append(reliable_path)
                save(model, env, *destinations, path)
                log_update(history, model, track, score, metrics, selected)
                if viewer:
                    viewer.saved(model.best_reward, metrics)
                print(f"{model.num_timesteps} steps | {score} | best {model.best_reward}", flush=True)
            return model

        return viewer.run(run_updates) if viewer else run_updates()
    finally:
        if viewer:
            viewer.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description="AI Racing PPO")
    parser.add_argument("mode", choices=["train", "resume", "eval", "watch"])
    parser.add_argument("--track", choices=TRACKS)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--preset", type=Path, help="Tuner JSON for eval or watch")
    variants.add_argument("--enlarged", action="store_true", help="Use the validated enlarged circuit")
    parser.add_argument("--model", type=Path, help="Trusted SB3 .zip checkpoint")
    parser.add_argument("--source-track", choices=TRACKS,
                        help="Training track of an existing checkpoint for cross-track eval or watch")
    parser.add_argument("--steps", type=int, default=100352,
                        help="Additional training steps, rounded up to full rollouts")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--screens", type=int, choices=range(1, 5),
                        help="Show accelerated training with 1 to 4 panels")
    parser.add_argument("--rolling-starts", action="store_true",
                        help="Train from 300-550 px/s on half of resets. Resume restores the setting.")
    args = parser.parse_args()
    setup = None
    if args.preset or args.enlarged:
        if args.mode not in ("eval", "watch"):
            parser.error("Tuning overrides apply only to eval and watch.")
        if args.enlarged:
            if args.track not in NEW_TRACKS:
                parser.error("Select one of the six spline circuits with --track.")
            setup = Setup(TrackSettings.enlarged(args.track))
        else:
            try:
                setup = Setup.load(args.preset)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            if args.track and args.track != setup.track.key:
                parser.error("The selected track differs from the saved preset.")
            args.track = setup.track.key
    args.track = args.track or cfg.ACTIVE_TRACK.__name__.split(".")[-1]
    if args.source_track and args.mode not in ("eval", "watch"):
        parser.error("--source-track applies only to eval and watch.")
    if args.source_track and not args.model:
        parser.error("Pass --model when evaluating a checkpoint from another track.")
    torch.set_num_threads(1)
    path = args.model or ROOT / "models" / args.track / "ppo.zip"
    if args.screens and args.mode not in ("train", "resume"):
        parser.error("--screens applies to train and resume.")
    if args.screens and args.mode == "train" and not args.model:
        run = datetime.now().strftime("live-%Y%m%d-%H%M%S-%f")
        path = path.parent / run / path.name
    if args.screens and args.mode == "resume" and not args.model:
        parser.error("Pass --model with the saved training path to resume a visual run.")
    if args.rolling_starts and args.mode != "train":
        parser.error("--rolling-starts is for new training runs only.")
    if path.suffix != ".zip" or args.steps < 1:
        parser.error("Use a .zip checkpoint and positive step count.")
    try:
        if args.mode in ("train", "resume"):
            train(args.track, path, args.steps, args.seed, args.mode == "resume",
                  rolling_starts=args.rolling_starts, screens=args.screens or 0)
        else:
            model = restore(path, args.source_track or args.track)
            result = drive(model, args.track, args.mode == "watch", setup=setup)
            if result is not None:
                print(result)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("Stopped. Completed updates remain on disk.")


if __name__ == "__main__":
    main()
