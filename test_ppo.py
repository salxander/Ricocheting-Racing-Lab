import csv
import io
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np
from gymnasium.utils.env_checker import check_env
from benchmark_ppo import GRIDS, benchmark
from model_manager import ModelManager
from neural_network import NeuralNetwork, NeuralNetworkBatch
from ppo_driver import DriverEnv, TRACKS, train, drive, restore, torch, evaluate_reliability
from ppo_evaluation import deterministic_driver, episode, rank, summarize
import configs
from geometry import segment_intersection
from tracks.circuits import NEW_TRACKS


class TestPPO(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "driver.zip"

    def test_tracks(self):
        self.assertEqual(configs.COLLISION_PENALTY, 5)
        for layout in TRACKS.values():
            env = DriverEnv(layout)
            check_env(env, skip_render_check=True)
            env.reset()
            for _ in range(configs.MAX_STEPS):
                _, reward, done, timeout, info = env.step([1, 0])
                if done or timeout:
                    break
            self.assertTrue(done and info["crashed"] and not timeout)
            self.assertAlmostEqual(reward, -configs.COLLISION_PENALTY -
                                   configs.TIME_PENALTY * configs.FIXED_DT)
            env.reset()
            env.steps = configs.MAX_STEPS - 1
            self.assertEqual(env.step([0, 0])[2:4], (False, True))

    def test_unfamiliar_circuit_geometry(self):
        for key, layout in NEW_TRACKS.items():
            with self.subTest(track=key):
                env = DriverEnv(layout)
                self.addCleanup(env.close)
                env.reset()
                walls = env.track.walls
                for a, b in combinations(walls, 2):
                    if not set(a).intersection(b):
                        self.assertIsNone(segment_intersection(*a, *b))
                for gate in env.track.checkpoints:
                    for wall in walls:
                        if not set(gate).intersection(wall):
                            self.assertIsNone(segment_intersection(*gate, *wall))
                self.assertFalse(env.track.check_collision(env.car))

    def test_resume(self):
        full = train("figure_eight", self.path, 512, 23, rollout=256)
        split = self.path.with_name("split.zip")
        first = train("figure_eight", split, 256, 23, rollout=256)
        resumed = train("figure_eight", split, 256, resume=True)
        self.assertEqual(resumed.num_timesteps, 512)
        self.assertFalse(torch.equal(first.policy.action_net.weight,
                                     resumed.policy.action_net.weight))
        for key, value in full.policy.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.policy.state_dict()[key]), key)
        self.assertEqual(drive(full, "figure_eight"), drive(resumed, "figure_eight"))
        with self.assertRaises(ValueError):
            restore(split, "oval")
        with self.assertRaises(FileExistsError):
            train("figure_eight", split, 256)

    def test_oval(self):
        model = train("oval", self.path, 128, rollout=128)
        self.assertEqual(drive(model, "oval"),
                         drive(restore(self.path.with_suffix(".best.zip"), "oval"), "oval"))

    def test_evolution_checkpoint_validation(self):
        manager = ModelManager(TRACKS["figure_eight"])
        manager.checkpoint_path = self.path.with_suffix(".npz")
        rng = np.random.default_rng(8)
        batch = NeuralNetworkBatch([NeuralNetwork(configs.NETWORK_SHAPE, rng)])
        manager.save_checkpoint(batch, 7, rng)
        with self.assertRaisesRegex(ValueError, "population"):
            manager.load_checkpoint(rng)
        with patch("model_manager.POPULATION_SIZE", 1), patch("model_manager.MAX_STEPS", 10):
            with self.assertWarnsRegex(UserWarning, "max_steps"):
                brains, generation = manager.load_checkpoint(rng)
            self.assertEqual(generation, 7)
            np.testing.assert_array_equal(brains[0].weights[0], batch.weights[0][0])

    def test_accelerated_display(self):
        import pygame
        from training_view import TrainingView

        with redirect_stdout(io.StringIO()):
            plain = train("figure_eight", self.path, 256, 42, rollout=128)
            visual = train("figure_eight", self.path.with_name("visible.zip"), 256,
                           42, rollout=128, screens=4)
        for key, value in plain.policy.state_dict().items():
            self.assertTrue(torch.equal(value, visual.policy.state_dict()[key]), key)
        self.assertFalse(pygame.display.get_init())
        env = DriverEnv(TRACKS["oval"])
        self.addCleanup(env.close)
        for count in range(1, 5):
            view = TrainingView(env.track, count, 0, 128, 128)
            try:
                env.reset()
                view.training_step(env, False, False)
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                with self.assertRaises(KeyboardInterrupt):
                    view.process_events()
            finally:
                view.close()

    def test_rolling_reset(self):
        env = DriverEnv(TRACKS["figure_eight"], rolling_starts=True)
        self.addCleanup(env.close)
        standing = DriverEnv(TRACKS["figure_eight"])
        self.addCleanup(standing.close)
        standing.reset()
        self.assertEqual(standing.car.speed, 0)
        sequences = []
        for _ in range(2):
            speeds = []
            for i in range(40):
                obs, _ = env.reset(seed=42 if i == 0 else None)
                car = env.car
                speeds.append(car.speed)
                self.assertTrue(car.speed == 0 or 300 <= car.speed <= 550)
                self.assertAlmostEqual(obs[len(configs.SENSOR_ANGLES)], car.speed / configs.MAX_SPEED)
                self.assertEqual(car.previous_position, (car.x, car.y))
                self.assertEqual(env.progress, standing.progress)
                self.assertEqual((car.laps, car.next_checkpoint), (0, 0))
                self.assertFalse(env.track.check_collision(car))
            sequences.append(speeds)
        self.assertEqual(*sequences)
        self.assertIn(0, speeds)
        self.assertGreater(max(speeds), 300)

    def test_replay_finishes_before_skipping_to_newest_drive(self):
        from training_view import Replay

        replay = Replay()
        first, middle, latest = range(240), range(50), range(90)
        self.assertEqual(replay.frame([], 0)[1], -1)
        self.assertEqual(replay.frame(first, 2), (first, 0))
        self.assertEqual(replay.frame(middle, 2.5), (first, 120))
        self.assertEqual(replay.frame(latest, 3.1), (first, 239))
        self.assertEqual(replay.frame(latest, 3.25), (latest, 0))

    def test_window_draws_while_worker_is_busy(self):
        from training_view import TrainingView

        env = DriverEnv(TRACKS["figure_eight"])
        self.addCleanup(env.close)
        view = TrainingView(env.track, 4, 0, 1, 1)
        self.addCleanup(view.close)
        env.reset()
        ready, release = Event(), Event()
        ui_thread = get_ident()
        frames = []
        draw = view.draw

        def train_one_step():
            self.assertNotEqual(ui_thread, get_ident())
            view.training_step(env, False, True)
            ready.set()
            self.assertTrue(release.wait(timeout=3))
            return "complete"

        def observe(now, paused):
            self.assertEqual(ui_thread, get_ident())
            draw(now, paused)
            if ready.is_set():
                frames.append(view.phase)
                if len(frames) == 3:
                    release.set()

        with patch.object(view, "draw", observe):
            self.assertEqual(view.run(train_one_step), "complete")
        self.assertEqual(frames[:3], ["Updating policy"] * 3)

    def test_pause_resume_and_stop_during_pause(self):
        import pygame
        from training_view import TrainingView

        env = DriverEnv(TRACKS["oval"])
        self.addCleanup(env.close)
        env.reset()
        view = TrainingView(env.track, 2, 0, 128, 128)
        self.addCleanup(view.close)
        space = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
        start = view.started
        with patch("training_view.time.monotonic", side_effect=[start + 1, start + 4]):
            pygame.event.post(space)
            view.process_events()
            self.assertEqual(view.paused_at, start + 1)
            pygame.event.post(space)
            view.process_events()
            self.assertIsNone(view.paused_at)
            self.assertAlmostEqual(view.started, start + 3)
        pygame.event.post(space)
        view.process_events()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        with self.assertRaises(KeyboardInterrupt):
            view.run(lambda: view.training_step(env, False, False))
        self.assertEqual(view.steps, 0)

    def test_deterministic_actions_match_predict(self):
        with redirect_stdout(io.StringIO()):
            model = train("figure_eight", self.path, 64, 42, rollout=64)
        rng = np.random.default_rng(123)
        obs = rng.uniform(-1, 1, (64, *model.observation_space.shape)).astype(np.float32)
        for bias in (0.45, 2.0, -2.0):
            with torch.no_grad():
                model.policy.action_net.bias[0] = bias
            predict = deterministic_driver(model)
            for reading in obs:
                expected, _ = model.predict(reading, deterministic=True)
                np.testing.assert_array_equal(predict(reading), expected)

    def test_sensors_and_fitness_match_scalar_math(self):
        from geometry import batch_observations

        rng = np.random.default_rng(15)
        for layout in TRACKS.values():
            env = DriverEnv(layout)
            self.addCleanup(env.close)
            track = env.track
            vehicles, expected = [], []
            for i in range(67):  # Two full blocks and a partial block.
                env.reset()
                car = env.car
                if i:
                    car.x, car.y, car.angle, car.speed = rng.uniform(
                        [0, 0, -360, 0], [1000, 700, 360, configs.MAX_SPEED])
                    car.next_checkpoint = i % len(track.checkpoints)
                vehicles.append(car)
                scalar = car.get_observation(track.wall_vectors)
                expected.append(scalar)
                np.testing.assert_array_equal(env._observe()[:-2], np.float32(scalar))
                self.assertEqual(car.calculate_fitness(track.checkpoints) / 1000, env._progress())
            batch = batch_observations(vehicles, track.wall_array, configs.SENSOR_ANGLES,
                                       configs.SENSOR_LENGTH, configs.MAX_SPEED)
            np.testing.assert_allclose(batch, expected, atol=1e-12, rtol=1e-12)

    def test_rolling_resume(self):
        split = self.path.with_name("split.zip")
        with redirect_stdout(io.StringIO()):
            full = train("figure_eight", self.path, 512, 23, rollout=256, rolling_starts=True)
            first = train("figure_eight", split, 256, 23, rollout=256, rolling_starts=True)
            resumed = train("figure_eight", split, 256, resume=True)
        self.assertEqual(resumed.rolling_speeds, [300, 550])
        self.assertNotEqual(first.race_state["gym"], resumed.race_state["gym"])
        self.assertEqual(full.race_state["gym"], resumed.race_state["gym"])
        for key, value in full.policy.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.policy.state_dict()[key]), key)
        self.assertEqual(drive(full, "figure_eight"), drive(resumed, "figure_eight"))

    def test_reliability_priority(self):
        def result(gates, crashed=False, second=None):
            return dict(gates=gates, crashed=crashed, timeout=not crashed, second_lap_step=second)

        idle = summarize([result(0)])
        crash = summarize([result(25, True, 700)])
        clean = summarize([result(20, second=950)])
        self.assertEqual(crash["successes"], 0)
        self.assertIsNone(idle["median_two_lap_s"])
        self.assertGreater(rank(crash), rank(idle))
        self.assertGreater(rank(clean), rank(crash))
        self.assertGreater(rank(summarize([result(4)])), rank(summarize([result(4, True)])))
        self.assertGreater(rank(summarize([result(20, second=900)])), rank(clean))
        mixed = summarize([result(23, second=900), result(25, True, 700), result(20, second=960)])
        self.assertEqual(mixed, dict(successes=2, median_gates=23, crashes=1, median_two_lap_s=15.5))

    def test_reliable_save_and_resume(self):
        path = self.path.with_name("ppo.zip")
        reliable = path.with_suffix(".reliable.zip")
        score = dict(successes=0, median_gates=3, crashes=5, median_two_lap_s=None)
        with patch("ppo_driver.evaluate_reliability", return_value=score) as evaluate, \
                redirect_stdout(io.StringIO()):
            train("figure_eight", path, 9 * 32, 23, rollout=32)
            self.assertFalse(reliable.exists())
            train("figure_eight", path, 32, resume=True)
            original = reliable.read_bytes()
            train("figure_eight", path, 10 * 32, resume=True)
            self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(reliable.read_bytes(), original)
        self.assertEqual(restore(reliable, "figure_eight").num_timesteps, 320)
        self.assertEqual(restore(path, "figure_eight").best_reliability, score)
        with path.with_name("training_history.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 20)
        self.assertEqual([r["update"] for r in rows if r["eval_starts"]], ["10", "20"])
        self.assertEqual([r["update"] for r in rows if r["selected_reliable"] == "True"], ["10"])
        self.assertEqual(rows[-1]["median_two_lap_s"], "")

    def test_unassisted_evaluation(self):
        with redirect_stdout(io.StringIO()):
            model = train("figure_eight", self.path, 64, 42, rollout=64, rolling_starts=True)
        py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        metrics = evaluate_reliability(model, "figure_eight")
        self.assertEqual(metrics["crashes"], 5)
        self.assertEqual(py_state, random.getstate())
        np.testing.assert_equal(np_state, np.random.get_state())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(len(set(GRIDS["original"])), 15)
        self.assertEqual(len(set(GRIDS["validation"])), 20)
        self.assertTrue(set(GRIDS["original"]).isdisjoint(GRIDS["validation"]))

    def test_benchmark_trace(self):
        class Straight:
            def predict(self, obs, deterministic):
                return [1, 0], None

        summary = self.path.with_suffix(".csv")
        trace = self.path.with_suffix(".trace.csv")
        with redirect_stdout(io.StringIO()):
            benchmark(Straight(), "figure_eight", [(5, 10)], [0, 50], summary, trace)
        with trace.open(newline="") as f:
            frames = list(csv.DictReader(f))
        with summary.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(frames), sum(int(r["steps"]) for r in rows))
        self.assertEqual(float(frames[0]["speed"]), 0)
        self.assertEqual(float(frames[0]["heading_deg"]), 5)
        self.assertEqual(float(frames[0]["y"]), 160)
        self.assertEqual(rows[0]["overrides"], "0")
        self.assertEqual(frames[int(rows[0]["steps"]) - 1]["crashed"], "True")
        cuts = [f for f in frames if f["requested_throttle"] != f["applied_throttle"]]
        self.assertGreater(len(cuts), 0)
        self.assertEqual(len(cuts), int(rows[1]["overrides"]))
        self.assertTrue(all(float(f["speed"]) >= 50 and float(f["applied_throttle"]) == 0
                            for f in cuts))
        with self.assertRaises(FileExistsError):
            benchmark(Straight(), "figure_eight", [(0, 0)], [0], summary)
        env = DriverEnv(TRACKS["figure_eight"])
        self.addCleanup(env.close)
        with self.assertRaisesRegex(ValueError, "Invalid start"):
            episode(Straight(), env, 0, 75)


if __name__ == "__main__":
    unittest.main()
