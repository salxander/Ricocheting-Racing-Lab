"""Simulate feedback controllers on a map before driving. No benchmark starts as inputs."""
import numpy as np

from car import Car
from configs import FIXED_DT
from track import Track
from wall_contact import WallContact
from line_driver import LineDriver


def preview(track, driver, contact):
    car = Car(*track.starting_position,track.starting_angle,None)
    # A flying lap following a short acceleration phase.
    car.speed = 330
    solver = WallContact(track)
    hits = 0
    for step in range(1,track.layout.max_steps+1):
        hit = solver.step(car,*driver(None,car),FIXED_DT)
        if hit:
            if not contact:
                return None
            hits += int(hit["new_contact"])
        if car.check_checkpoint(track.checkpoints, solver.path if hit else None) and car.laps == 2:
            return step,hits
    return None


def population(contact):
    if contact == 'limit':
        return [(600,1.15,1.05,.17,180,d) for d in (45,50,53,55,57,59)]
    if contact:
        return [(600,1.15,1.05,.17,180,d) for d in (57,59,61,63,65,67)]
    return [(600,.85,.85,.2,110,d) for d in (18,21,24,27,30,33)]


def evolve(layout, contact, generations=3, verbose=False):
    track = Track(layout)
    rng = np.random.default_rng(42)
    candidates = population(contact)
    pool = []
    for gen in range(generations):
        for params in candidates:
            result = preview(track, LineDriver(layout, params), contact is True)
            if verbose:
                print(layout.title,gen,params,result,flush=True)
            if result and bool(result[1]) == (contact is True):
                pool.append((result,params))
        pool.sort()
        parents = [x[1] for x in pool[:3]] or candidates
        candidates = []
        for i in range(6):
            parent = parents[i%len(parents)]
            change = rng.normal(size=6)*[9,.06,.07,.02,24,2.5]
            child = np.clip(parent+change,[550,.75,.7,.12,75,20],[600,1.5,1.4,.28,300,72])
            candidates.append(tuple(map(float,child)))
    if not pool:
        raise ValueError(f"No valid plan for {layout.title}")
    return pool[0][1]
