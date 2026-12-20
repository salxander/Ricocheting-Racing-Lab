"""Simulate feedback controllers on a map before driving. No benchmark starts as inputs."""
import math

import numpy as np

from car import Car
from configs import FIXED_DT
from track import Track
from wall_contact import DEFAULT_COLLISION, WallContact
from line_driver import LineDriver
from physics import STANDARD


def preview(track, driver, contact, *, speed=330, heading=0, lateral=0, physics=STANDARD,
            collision=DEFAULT_COLLISION):
    car = Car(*track.starting_position,track.starting_angle,None,physics)
    # A flying lap following a short acceleration phase.
    angle = math.radians(car.angle)
    car.x += lateral * math.sin(angle)
    car.y += lateral * math.cos(angle)
    car.angle += heading
    car.speed = min(speed * (physics.max_speed / STANDARD.max_speed), physics.max_speed)
    solver = WallContact(track, collision)
    if track.check_collision(car):
        return None
    hits = 0
    for step in range(1,track.layout.max_steps+1):
        hit = solver.step(car,*driver(None,car),FIXED_DT)
        if hit:
            if not contact:
                return None
            hits += int(hit["new_contact"])
        if car.check_checkpoint(track.checkpoints, solver.path if hit else None) and car.next_checkpoint==0:
            if car.laps==2:
                return step,hits
            solver.reset_objects()
    return None
