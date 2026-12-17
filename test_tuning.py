"""Checks for frozen evaluation, world geometry and the interactive tuning screen."""
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np
import pygame

import configs
from camera import Camera
from model_manager import ModelManager
from neural_network import NeuralNetwork, NeuralNetworkBatch
from layouts import NEW_TRACKS, Setup, TrackSettings, build_layout
from physics import AGILE, STANDARD
from ppo_driver import DriverEnv, restore
from trials import Attempt, ROOT
from tuning import Tuner, SIZE


class TestTuning(unittest.TestCase):
    def test_enlarged_layouts(self):
        for key in NEW_TRACKS:
            with self.subTest(circuit=key):
                self.assertIs(build_layout(TrackSettings(key)), NEW_TRACKS[key])
                setup = Setup(TrackSettings.enlarged(key))
                run = Attempt(setup, "reference")
                self.addCleanup(run.env.close)
                camera = Camera.for_track(run.track, SIZE)
                for point in run.track.outer_vertices:
                    self.assertTrue(pygame.Rect((0, 0), SIZE).collidepoint(camera.point(point)))
                for gate in run.track.checkpoints:
                    self.assertAlmostEqual(np.linalg.norm(np.subtract(*gate)), 140)
                while not run.outcome:
                    run.step()
                self.assertEqual(run.outcome, "Time limit")
                self.assertGreaterEqual(run.car.laps, 2)
                follow = Camera.for_track(run.track, SIZE, run.car)
                self.assertEqual(follow.point((run.car.x, run.car.y)), (620, 400))

    def test_invalid_geometry_and_presets(self):
        with self.assertRaises(ValueError):
            build_layout(TrackSettings("laguna_seca", 1, 250))
        with self.assertRaises(ValueError):
            replace(STANDARD, steering=90)
        with self.assertRaises(ValueError):
            replace(STANDARD, grip=float("nan"))
        with self.assertRaises(ValueError):
            TrackSettings("unknown")

    def test_physics_is_per_attempt(self):
        track = TrackSettings("figure_eight")
        car = replace(AGILE, max_speed=820, length=54, width=30, acceleration=600, brake_power=240)
        a = Attempt(Setup(track, car), "manual")
        b = Attempt(Setup(track), "manual")
        self.addCleanup(a.env.close)
        self.addCleanup(b.env.close)
        a.step((1, 0))
        b.step((1, 0))
        self.assertEqual((a.car.speed, b.car.speed), (10, 5))
        self.assertEqual(a.car.surface.get_size(), (54, 30))
        a.step((-1, 0))
        self.assertEqual(a.car.speed, 6)
        a.car.speed = 300
        self.assertEqual(a.env._observe()[-3], 0.5)
        a.car.speed = 800
        self.assertEqual(a.env._observe()[-3], 1)
        a.car.y = 87
        self.assertTrue(a.track.check_collision(a.car))
        self.assertTrue(a.track.batch_collisions([a.car], car.length, car.width)[0])
        self.assertLess(AGILE.turning_radius(200), STANDARD.turning_radius(200))

    def test_strict_resume(self):
        for env in (DriverEnv(NEW_TRACKS["lime_rock"], physics=AGILE),
                    DriverEnv(build_layout(TrackSettings.enlarged("lime_rock")))):
            self.addCleanup(env.close)
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                restore(ROOT / "results/figure_eight_ppo.zip", "lime_rock", env)

    def test_evolution_metadata(self):
        rng = np.random.default_rng(19)
        brain = NeuralNetwork(configs.NETWORK_SHAPE, rng)
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "driver.npz"
            brain.save(driver)
            self.assertEqual(NeuralNetwork.load(driver).training_physics, STANDARD)
            with np.load(driver, allow_pickle=False) as source:
                old = {k: source[k] for k in source.files if k != "physics"}
            np.savez(driver, **old)
            self.assertEqual(NeuralNetwork.load(driver).training_physics, STANDARD)
            manager = ModelManager(configs.ACTIVE_TRACK)
            manager.checkpoint_path = Path(tmp) / "population.npz"
            manager.save_checkpoint(NeuralNetworkBatch([brain]), 5, rng)
            with patch("model_manager.STANDARD", AGILE):
                with self.assertRaisesRegex(ValueError, "physics"):
                    manager.load_checkpoint(rng)

    def test_tuner_edit_restart_and_reload(self):
        pygame.display.init()
        pygame.font.init()
        self.addCleanup(pygame.display.quit)
        self.addCleanup(pygame.font.quit)
        args = SimpleNamespace(track="orlando_speedway", driver="manual", preset=None)
        screen = Tuner(args)
        self.addCleanup(lambda: screen.attempt.env.close())

        def click(x, y):
            screen.draw()
            screen.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1), SIZE)
            screen.event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1), SIZE)

        click(1175, 174)
        for ch in "750":
            screen.event(pygame.event.Event(pygame.KEYDOWN, key=ord(ch), unicode=ch), SIZE)
        click(1070, 214)
        self.assertEqual(screen.attempt.car.physics.max_speed, 600)
        self.assertTrue(screen.changed())
        click(280, 678)
        self.assertEqual(screen.attempt.car.physics.max_speed, 750)
        self.assertNotEqual(screen.attempt.car.physics.acceleration, 300)
        click(513, 678)
        self.assertTrue(screen.follow)
        with tempfile.TemporaryDirectory() as tmp, patch("tuning.PRESETS", Path(tmp)):
            click(894, 729)
            saved = screen.setup()
            click(704, 676)
            self.assertNotEqual(saved, screen.setup())
            click(994, 729)
            self.assertEqual(saved, screen.attempt.setup)
