"""Check two laps from rest across career equipment and track options."""
from itertools import product
from perception import Reaction
from garage import CARS, WALLS
from rivals import BASE, LineDriver, Track, course, preview


def verify(combo):
    car, hard, level = combo
    track = Track(course(hard))
    track.layout.max_steps = 3600
    p = CARS[car].physics
    driver = LineDriver(track.layout, BASE[level], p)
    failures = []
    for wall in WALLS:
        w = WALLS[wall].physics
        result = preview(track,Reaction(level,driver),True,speed=0,physics=p,collision=w)
        if result is None:
            failures.append((*combo,wall))
        elif wall=="stock" and result[1]==0:
            # No wall touches means changing wall response cannot change this path.
            break
    return failures


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    cases = list(product(CARS,(False,True),range(4)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        failures = [f for batch in pool.map(verify,cases) for f in batch]
    print(len(cases)*len(WALLS), "combinations,",len(failures),"failures")
    for f in failures[:25]:
        print(f)
    raise SystemExit(bool(failures))

