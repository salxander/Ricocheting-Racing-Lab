"""CPU search. The worker receives immutable settings, never a live car."""
from dataclasses import dataclass, replace
import numpy as np

from layouts import course
from line_driver import LineDriver
from physics import CarPhysics
from garage import CARS, WALLS
from preview import preview
from track import Track
from wall_contact import CollisionPhysics
from perception import Reaction

NAMES = ("Rookie", "Apex", "Ricochet", "Vector")
BASE = ((245, .64, .62, .21, 110, 8),
        (470, .81, .81, .2, 110, 20),
        (575, 1.07, 1., .17, 180, 52), (600, 1.15, 1.05, .17, 180, 45))
LOW = ((230, .55, .5, .17, 80, 0),
       (410, .72, .72, .15, 80, 10),
       (520, .85, .8, .14, 100, 25), (520, .85, .8, .14, 100, 25))
HIGH = ((325, .75, .73, .24, 150, 18),
        (560, 1., 1., .24, 170, 40),
        (600, 1.4, 1.3, .24, 260, 72), (600, 1.4, 1.3, .24, 260, 72))


@dataclass(frozen=True)
class TestSetup:
    car: CarPhysics
    walls: CollisionPhysics
    hard: bool = False
    instant: bool = True


def equipment(setup):
    if isinstance(setup, TestSetup):
        return Track(course(setup.hard)), setup.car, setup.walls
    car, walls, hard = setup[:3]
    p = CARS[car].physics
    if len(setup)>3 and setup[3]:
        p = replace(p,reverse_speed=150)
    return Track(course(hard)), p, WALLS[walls].physics


def search(setup, level, parent, seed, known=None, tactic=1.):
    track, physics, walls = equipment(setup)
    if known is not None:
        track.patches = known
        track.layout.max_steps = 3600
    rng = np.random.default_rng(seed)
    best = (float("inf"), float("inf"))
    winner = BASE[level]
    trials = [parent]
    if parent != BASE[level]:
        trials.append(BASE[level])
    for i in range(2 + level * 2):
        delta = rng.normal(size=6) * [26, .06, .07, .02, 19, 5]
        candidate = np.clip(np.array(parent) + delta, LOW[level], HIGH[level])
        if level >= 2 and i == 0:
            candidate[5] = rng.uniform(58, 70)
        trials.append(tuple(candidate.tolist()))
    chosen = tactic
    for i,params in enumerate(trials):
        driver = LineDriver(track.layout,params,physics)
        style = tactic
        if known is not None:
            if known and i:
                style = (0., .55, 1., 1.25 if level>=2 else .75)[(i-1)%4]
            driver.tactic = style
            driver = Reaction(level,driver,known,known, isinstance(setup,TestSetup) and setup.instant)
        result = preview(track, driver, level >= 2,
                         physics=physics, collision=walls)
        if result and result < best:
            best, winner = result, params
            chosen = style
    return winner if known is None else (winner,chosen)

