"""Run matched experiments for the clean and wall-assisted racing planners."""
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from configs import FIXED_DT
from layouts import NEW_TRACKS, ReferenceDriver, TrackSettings, build_layout, time_limit
from line_driver import LineDriver
from line_search import evolve
from physics import STANDARD
from race_comparison import attempt
from racing_env import RacingEnv
from tracks.procedural import generate
from wall_contact import DEFAULT_COLLISION

STARTS = {
    "Center grid": (0, 0, 0),
    "Offset +10 px": (0, 10, 0),
    "Offset -10 px": (0, -10, 0),
    "Heading +5°": (5, 0, 0),
    "Heading -5°": (-5, 0, 0),
    "Rolling 200 px/s": (0, 0, 200),
}
DRIVERS = ("Reference", "Clean planner", "Wall-assisted planner")


def circuit(key):
    if isinstance(key, int):
        return generate(key)
    settings = TrackSettings.enlarged(key)
    return SimpleNamespace(**vars(build_layout(settings)), max_steps=time_limit(settings))


def save_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_experiment(track_keys, cars, starts, duration, mode, generations, output, notify, stop,
                   *, test_name="Racing benchmark", collision=DEFAULT_COLLISION):
    """Test every driver with identical starts, physics and time on each circuit."""
    if mode not in {"frozen", "tuned", "compare"}:
        raise ValueError("Unknown experiment mode.")
    if not track_keys or not cars or not starts or not math.isfinite(duration) or not 5 <= duration <= 120:
        raise ValueError("Select circuits, cars and starts, with a time limit from 5 to 120 seconds.")
    ticks = round(duration / FIXED_DT)
    modes = ("frozen", "tuned") if mode == "compare" else (mode,)
    rows, summaries, plans = [], [], []
    plan_cache = {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    jobs_completed = 0
    total = len(track_keys)*len(cars)*(1+2*len(modes))*len(starts)
    status = "interrupted"
    try:
        for key in track_keys:
            if stop.is_set():
                return
            layout = circuit(key)
            notify("status", f"Preparing {layout.title}")
            for car_label, physics in cars:
                specs = [(DRIVERS[0], False, "reference")]
                specs.extend((name, walls, policy) for policy in modes
                             for name, walls in zip(DRIVERS[1:], (False, True)))
                for name, walls, policy in specs:
                    if stop.is_set():
                        return
                    label = name if policy == "reference" else f"{name} ({policy})"
                    notify("status", f"{layout.title} · {car_label} · {label}")
                    problem = ""
                    if policy == "reference":
                        reference = ReferenceDriver(layout, physics)
                        driver = lambda obs, car: reference.action(car)
                    else:
                        plan_car = STANDARD if policy == "frozen" else physics
                        plan_collision = collision if policy == "tuned" and walls else DEFAULT_COLLISION
                        budget = 3 if policy == "frozen" else generations
                        horizon = layout.max_steps if policy == "frozen" else max(layout.max_steps, ticks)
                        plan_key = (key, walls, plan_car, budget, horizon, plan_collision)
                        if plan_key not in plan_cache:
                            planning_layout = SimpleNamespace(**(vars(layout) | {"max_steps": horizon}))
                            try:
                                plan_cache[plan_key] = evolve(planning_layout, walls, budget,
                                                              robust_contact=walls, physics=plan_car,
                                                              collision=plan_collision)
                            except ValueError as error:
                                plan_cache[plan_key] = str(error)
                        params = plan_cache[plan_key]
                        if isinstance(params, str):
                            problem = params
                        else:
                            driver = LineDriver(layout, params, plan_car)
                            plans.append(dict(track=layout.title, car=car_label, driver=label,
                                              params=params, planning_car=asdict(plan_car),
                                              planning_collision=asdict(plan_collision),
                                              planning_limit_s=horizon*FIXED_DT))
                    env = RacingEnv(layout, physics=physics, max_steps=ticks, recoverable_walls=walls,
                                    collision=collision)
                    group = []
                    test_id = f"T{len(summaries)+1:03d}"
                    best = None
                    try:
                        for start_label, (heading, lateral, speed) in starts:
                            if stop.is_set():
                                return
                            metrics = {}
                            issue = problem
                            if speed > physics.max_speed:
                                issue = "Starting speed exceeds this car's top speed."
                            if not issue:
                                try:
                                    metrics, frames = attempt(env, driver, (heading, lateral), record=True,
                                                              starting_speed=speed)
                                except ValueError as error:
                                    if str(error) != "Invalid starting position":
                                        raise
                                    issue = str(error)
                            result = dict(test=test_name, test_id=test_id, track=layout.title,
                                          car=car_label, driver=label, start=start_label,
                                          heading_deg=heading, offset_px=lateral, start_px_s=speed,
                                          time_limit_s=ticks*FIXED_DT,
                                          outcome=("Skipped" if issue else "Crash" if metrics["crashed"]
                                                   else "Time limit"),
                                          reason=issue,
                                          **{k: metrics.get(k) for k in ("ticks", "gates", "laps", "lap_ticks",
                                                 "best_s", "two_lap_s", "impacts", "contact_ticks",
                                                 "energy_lost")})
                            rows.append(result)
                            group.append(result)
                            if metrics:
                                valid_lap = not metrics["crashed"] and metrics["best_s"] is not None
                                rank = ((1, -round(metrics["best_s"]/FIXED_DT), metrics["gates"])
                                        if valid_lap else (0, metrics["gates"], metrics["ticks"]))
                                if best is None or rank > best[0]:
                                    best = (rank, result, frames)
                            jobs_completed += 1
                            notify("progress", (jobs_completed, total))
                    finally:
                        env.close()
                    clean_laps = [r["best_s"] for r in group
                                  if r["outcome"] == "Time limit" and r["best_s"] is not None]
                    run_gates = [r["gates"] for r in group if r["gates"] is not None]
                    replay_file = ""
                    if best is not None:
                        _, result, frames = best
                        replay_file = f"{test_id}.json"
                        (output/replay_file).write_text(json.dumps(dict(
                            result=result, frames=frames, track_key=key, physics=asdict(physics),
                            collision=asdict(collision), recoverable=walls, horizon=ticks,
                            gates_per_lap=len(layout.CHECKPOINTS)), separators=(",", ":")), encoding="utf-8")
                    summary = dict(test=test_name, test_id=test_id, track=layout.title,
                                   car=car_label, driver=label, replay=replay_file,
                                   completed_lap=len(clean_laps), starts=len(group),
                                   median_best_lap_s=median(clean_laps) if clean_laps else None,
                                   fastest_lap_s=min(clean_laps) if clean_laps else None,
                                   median_final_gates=median(run_gates) if run_gates else None,
                                   crashes=sum(r["outcome"] == "Crash" for r in group),
                                   skipped=sum(r["outcome"] == "Skipped" for r in group),
                                   wall_impacts=sum(r["impacts"] or 0 for r in group))
                    summaries.append(summary)
                    notify("summary", summary)
        status = "complete"
    finally:
        if stop.is_set():
            status = "stopped"
        save_csv(output/"runs.csv", rows)
        save_csv(output/"summary.csv", summaries)
        (output/"experiment.json").write_text(json.dumps(dict(status=status, track_keys=track_keys,
            cars={name: asdict(p) for name,p in cars}, starts=dict(starts), duration=duration,
            mode=mode, test=test_name, collision=asdict(collision), tuning_generations=generations,
            planned_runs=total,
            recorded_runs=jobs_completed, plans=plans), indent=2), encoding="utf-8")
        notify("saved", output)
