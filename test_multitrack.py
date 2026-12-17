"""Regression checks for the V2.2 training and evaluation split."""
import unittest

import numpy as np

from multitrack import CourseEnv, TRAIN_TRACKS, VALIDATION_TRACK, TEST_TRACKS, TEST_STARTS, rank


class TestMultiTrack(unittest.TestCase):
    def test_training_schedule_is_seeded_and_has_no_leakage(self):
        self.assertTrue(set(TRAIN_TRACKS).isdisjoint((*TEST_TRACKS, VALIDATION_TRACK)))
        self.assertNotIn(VALIDATION_TRACK, TEST_TRACKS)
        self.assertEqual(len(set(TEST_STARTS)), 20)
        a = CourseEnv(TRAIN_TRACKS, vary_starts=True)
        b = CourseEnv(TRAIN_TRACKS, vary_starts=True)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        seen = set()
        for i in range(50):
            start = {"seed": 42} if i == 0 else {}
            obs_a, _ = a.reset(**start)
            obs_b, _ = b.reset(**start)
            self.assertEqual(a.course_index, b.course_index)
            self.assertFalse(a.track.check_collision(a.car))
            np.testing.assert_array_equal(obs_a, obs_b)
            seen.add(a.course_index)
        self.assertEqual(len(seen), len(TRAIN_TRACKS))

    def test_lookahead_preserves_original_inputs_and_wraps(self):
        key = TRAIN_TRACKS[0]
        old = CourseEnv((key,))
        new = CourseEnv((key,), lookahead=True)
        self.addCleanup(old.close)
        self.addCleanup(new.close)
        old.reset(seed=1)
        new.reset(seed=1)
        for i in (0, len(new.track.checkpoints)-1):
            old.car.next_checkpoint = new.car.next_checkpoint = i
            features = new._observe()
            self.assertTrue(new.observation_space.contains(features))
            np.testing.assert_array_equal(features[:-2], old._observe())
            old.car.next_checkpoint = (i+1) % len(new.track.checkpoints)
            np.testing.assert_array_equal(features[-2:], old._observe()[-2:])

    def test_clean_laps_rank_ahead_of_progress_from_a_crash(self):
        clean = dict(clean=True, two_lap_s=20.0, progress=2.0, outcome="Time limit")
        crash = dict(clean=False, two_lap_s=18.0, progress=2.8, outcome="Crash")
        self.assertGreater(rank([clean]), rank([crash]))
