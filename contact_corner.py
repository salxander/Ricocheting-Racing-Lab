"""A fixed late-entry corner for comparing clean and wall-assisted lines."""
from itertools import product
import json
from types import SimpleNamespace

from car import Car
from configs import FIXED_DT
from geometry import segment_intersection
from multitrack import pose
from wall_contact import WallContact

WALLS = [((0,370),(285,370)), ((285,370),(430,225)), ((430,225),(430,80)),
         ((0,260),(270,260)), ((270,260),(270,80))]
BOUNDS = [(min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])) for a,b in WALLS]
OUTLINE = [(0,260),(270,260),(270,80),(430,80),(430,225),(285,370),(0,370)]
EXIT = ((285,120),(414,120))


def corner_run(params, contact, *, record=False):
    brake_x, turn_x, speed_cap, accelerate_y = params
    car = Car(215, 325, 0, (0, 0, 0))
    car.speed = 480
    solver = WallContact(SimpleNamespace(walls=WALLS, wall_bounds=BOUNDS))
    frames = [pose(car)] if record else None
    hits = 0
    energy = 0.
    for step in range(1, 161):
        throttle = (max(-1, min(1, (speed_cap-car.speed)/10))
                    if car.x >= brake_x and car.y >= accelerate_y else 1)
        steering = (max(-1, min(1, (90-car.angle)/9))
                    if car.x >= turn_x or car.angle > 3 else 0)
        if contact:
            hit = solver.step(car, throttle, steering, FIXED_DT)
            if hit:
                hits += 1
                energy += hit["energy_lost"]
        else:
            car.update(throttle, steering, FIXED_DT)
            corners = car.get_corners()
            crossed_wall = any(segment_intersection(a,b,c,d)
                               for a,b in zip(corners, corners[1:]+corners[:1])
                               for c,d in WALLS)
            if crossed_wall:
                return None
        if record:
            frames.append(pose(car))
        if car.y <= EXIT[0][1]:
            exit_point = segment_intersection(car.previous_position, (car.x, car.y), *EXIT)
            if exit_point and 75 < car.angle < 105:
                return dict(steps=step, seconds=step*FIXED_DT, contacts=hits,
                            energy_lost=round(energy,3), exit_speed=round(car.speed,3),
                            params=list(params), frames=frames)
            return None
        if not (40 < car.x < 445 and 75 < car.y < 395):
            return None
    return None


def run_corner(out):
    from circuit_lab import ROOT
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    parameters = list(product(range(215,330,10), range(215,338,6),
                              (220,270,320,370,420,480,550,600), (175,220,260,285)))
    winners = {}
    for contact in (False, True):
        best = None
        completed = 0
        for params in parameters:
            result = corner_run(params, contact)
            if result and bool(result["contacts"]) == contact:
                completed += 1
                if best is None or result["steps"] < best["steps"]:
                    best = result
        if best:
            winner = corner_run(best["params"], contact, record=True)
            winner["completed_controllers"] = completed
            winners["Wall-assisted" if contact else "Clean"] = winner
    out.mkdir(parents=True)
    for label, result in winners.items():
        print(label, result["seconds"], "seconds |", result["contacts"], "contacts", flush=True)
    (out / "results.json").write_text(json.dumps(
        {"controllers_per_mode": len(parameters), "speed_at_start": 480,
         "results": {label: {key: val for key, val in result.items() if key != "frames"}
                     for label, result in winners.items()}}, indent=2), encoding="utf-8")
    template = (ROOT / "tracks/transfer_replay.html").read_text(encoding="utf-8")
    template = template.replace(
        "Standing starts · The reference driver uses the centerline and braking distance. Red marks a crash.",
        "Same entry at 480 px/s · Fastest clean and wall-assisted scripted controllers in the tested grid.")
    runs = [dict(result, driver=label, outcome="Sector exit", laps=0, gates=1)
            for label, result in winners.items()]
    data = [dict(title="Late-entry corner", outer=OUTLINE, inner=[], gates=[EXIT], runs=runs)]
    (out / "replay.html").write_text(template.replace("__REPLAY_DATA__", json.dumps(data)),
                                     encoding="utf-8")
