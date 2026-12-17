"""Matched standing starts. Record each lap and every gate through the full horizon."""
import csv
from pathlib import Path
from statistics import median
import json

from configs import FIXED_DT
from layouts import ReferenceDriver
from tracks.procedural import generate
from ppo_driver import DriverEnv


def attempt(env, driver, start, record=False, *, starting_speed=0):
    from multitrack import place

    observation, _ = env.reset()
    car = env.car
    place(car, *start)
    if env.track.check_collision(car):
        raise ValueError("Invalid starting position")
    car.speed = starting_speed
    env.progress = env._progress()
    observation = env._observe()
    laps, frames = [], []
    contact_ticks = impacts = 0
    energy = 0.
    while True:
        if record:
            frames.append((car.x, car.y, car.angle, impacts))
        observation, _, crashed, timeout, info = env.step(driver(observation, car))
        hit = info.get("contact")
        if hit is not None:
            contact_ticks += 1
            impacts += int(hit.get("new_contact", True))
            energy += hit["energy_lost"]
        if car.laps > len(laps):
            laps.append(env.steps)
        if crashed or timeout:
            break
    if record:
        frames.append((car.x, car.y, car.angle, impacts))
    return dict(heading=start[0], lateral=start[1], ticks=env.steps, crashed=crashed,
                gates=car.laps*len(env.track.checkpoints)+car.next_checkpoint,
                laps=len(laps), lap_ticks=laps, two_lap_s=laps[1]*FIXED_DT if len(laps)>=2 else None,
                best_s=car.best_lap, impacts=impacts, contact_ticks=contact_ticks,
                energy_lost=energy), frames


def reference(layout):
    controller = ReferenceDriver(layout)
    return lambda obs, car: controller.action(car)


def compare(drivers, seeds, output):
    from ppo_evaluation import DEVELOPMENT_STARTS
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.csv").open("x", newline="") as file:
        writer = None
        for seed in seeds:
            layout = generate(seed)
            for label, (factory, walls) in drivers.items():
                env = DriverEnv(layout, max_steps=layout.max_steps, recoverable_walls=walls)
                try:
                    rows = []
                    driver = factory(layout)
                    for start in DEVELOPMENT_STARTS:
                        row, _ = attempt(env, driver, start)
                        row.update(seed=seed, driver=label, recoverable=walls)
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                    file.flush()
                    valid = [r for r in rows if not r["crashed"] and r["laps"] >= 2]
                    times = [r["two_lap_s"] for r in valid]
                    print(seed, label, len(valid), median(times) if valid else None,
                          median(r["gates"] for r in rows), sum(r["impacts"] for r in rows),
                          flush=True)
                finally:
                    env.close()


def plans(directory, mode, *, robust_contact=False):
    from line_search import evolve
    from line_driver import LineDriver

    def factory(layout):
        params = evolve(layout, mode, robust_contact=robust_contact)
        path = Path(directory)/f"{layout.seed}-{mode}.json"
        path.write_text(json.dumps(params))
        return LineDriver(layout, params)
    return factory


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(920,924)))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ppo", nargs=2, type=Path)
    modes.add_argument("--contact-plans", type=Path,
                       help="Retest saved contact plans under crash rules")
    modes.add_argument("--robust-contact", action="store_true",
                       help="Screen contact plans against additional rolling starts")
    args = parser.parse_args()
    drivers = {"Reference": (reference,False)}
    if args.contact_plans:
        from line_driver import LineDriver

        def without_contact(layout):
            path = args.contact_plans / f"{layout.seed}-True.json"
            return LineDriver(layout, json.loads(path.read_text(encoding="utf-8")))
        drivers = {"Contact plan under crash rules": (without_contact, False)}
    elif args.ppo:
        from circuit_lab import torch, actor, PPO
        torch.set_num_threads(1)
        for name,model_path,contact in zip(("Clean PPO","Contact PPO"),args.ppo,(False,True)):
            controller = actor(PPO.load(model_path,device="cpu"))
            drivers[name] = (lambda layout,driver=controller: driver,contact)
    else:
        for name,mode in (("Clean",False),("Contact",True),("Limit","limit")):
            drivers[name] = (plans(args.out,mode,robust_contact=args.robust_contact),mode is True)
    compare(drivers,args.seeds,args.out)
