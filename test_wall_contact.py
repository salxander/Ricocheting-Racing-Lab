"""The experimental wall solver must dissipate energy and keep the car on track."""
import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from layouts import TrackSettings, build_layout
from racing_env import RacingEnv
from physics import STANDARD
from car import Car
from wall_contact import WallContact
from tracks.procedural import generate


class TestWallContact(unittest.TestCase):
    def test_late_entry_wall_redirect(self):
        from contact_corner import corner_run
        clean = corner_run((215, 215, 480, 285), False)
        assisted = corner_run((215, 233, 600, 175), True)
        self.assertEqual(clean["steps"], 36)
        self.assertEqual(assisted["steps"], 35)
        self.assertEqual(assisted["contacts"], 1)
        self.assertGreater(assisted["energy_lost"], 0)

    def test_layout_is_seeded_and_validated(self):
        a = generate(920)
        generate.cache_clear()
        b = generate(920)
        self.assertEqual(a.CHECKPOINTS, b.CHECKPOINTS)
        self.assertGreater(b.reference_lap, 0)

    def test_free_motion_and_legacy_reward_match(self):
        layout = build_layout(TrackSettings("figure_eight"))
        a = RacingEnv(layout)
        b = RacingEnv(layout, recoverable_walls=True)
        a.reset()
        b.reset()
        for _ in range(30):
            x, y = a.step((1, 0)), b.step((1, 0))
            self.assertEqual(x[1:4], y[1:4])
            self.assertIsNone(y[4]["contact"])
            self.assertEqual((a.car.x, a.car.y, a.car.angle), (b.car.x, b.car.y, b.car.angle))

    def test_head_on_hit_rebounds_without_crossing(self):
        track = SimpleNamespace(walls=[((100, -100), (100, 100))],
                                wall_bounds=[(100, 100, -100, 100)])
        state = WallContact(track)
        car = Car(79, 0, 0, (0, 0, 0))
        car.speed = STANDARD.max_speed
        hit = state.step(car, 1, 0, 1/60)
        self.assertGreater(hit["energy_lost"], 0)
        self.assertLess(state.slip.x, 0)
        self.assertLess(max(x for x, _ in car.get_corners()), 100)
        state.step(car, 0, 0, 1/60)
        self.assertLess(car.x, 79)

    def test_contact_does_not_end_attempt_or_credit_gate(self):
        layout = build_layout(TrackSettings("figure_eight"))
        a = RacingEnv(layout)
        b = RacingEnv(layout, recoverable_walls=True)
        for env in (a, b):
            env.reset()
            env.car.x, env.car.y, env.car.angle = 250, 96, 90
            env.car.speed = 500
            env.progress = env._progress()
        self.assertTrue(a.step((0, 0))[2])
        _, _, done, timeout, info = b.step((0, 0))
        self.assertFalse(done or timeout)
        self.assertGreater(info["contact"]["energy_lost"], 0)
        self.assertFalse(b.track.check_collision(b.car))
        self.assertEqual(b.car.next_checkpoint, 0)
