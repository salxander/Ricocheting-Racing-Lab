"""Compare two frozen fine-tuned PPO checkpoints on identical starts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
from stable_baselines3 import PPO

from multitrack import CourseEnv, ROOT, TEST_STARTS, TEST_TRACKS, place
from ppo_evaluation import deterministic_driver


def drive(track, start, predict, probe, switch_gate=None, switch_to=None):
    env = CourseEnv((track,))
    try:
        env.reset()
        car = env.car
        place(car, *start)
        if env.track.check_collision(car):
            raise ValueError(f"Invalid start on {track}: {start}")
        env.progress = env._progress()
        obs = env._observe()
        frames = []
        for step in range(env.max_steps):
            gate = car.laps * len(env.track.checkpoints) + car.next_checkpoint
            driver = switch_to if switch_gate is not None and gate >= switch_gate else predict
            throttle, steering = map(float, driver(obs))
            other_throttle, other_steering = map(float, probe(obs))
            frames.append(dict(step=step, gate=gate, x=car.x, y=car.y, heading=car.angle,
                               speed=car.speed, throttle=throttle, steering=steering,
                               probe_throttle=other_throttle, probe_steering=other_steering,
                               crashed=False))
            obs, _, crashed, timeout, _ = env.step((throttle, steering))
            if crashed or timeout:
                result = dict(steps=step+1, gates=car.laps * len(env.track.checkpoints)
                              + car.next_checkpoint, laps=car.laps, speed=car.speed,
                              crashed=crashed, clean=timeout and car.laps >= 2)
                frames.append(dict(step=step+1, gate=result["gates"], x=car.x, y=car.y,
                                   heading=car.angle, speed=car.speed, throttle=None, steering=None,
                                   probe_throttle=None, probe_steering=None, crashed=crashed))
                return result, frames
    finally:
        env.close()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def control_swaps(early, late):
    """Evaluate each mixed controller from the same 20 starts per track."""
    rows = []
    for track in TEST_TRACKS:
        for label, throttle, steering in (("Early throttle + final steering", early, late),
                                          ("Final throttle + early steering", late, early)):
            def mixed(obs):
                return throttle(obs)[0], steering(obs)[1]

            for start in TEST_STARTS:
                result, _ = drive(track, start, mixed, late)
                rows.append(dict(track=track, driver=label, angle=start[0], offset=start[1],
                                 **result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/v22_1m_seed_42/ppo-finetuned")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory.")
    torch.set_num_threads(1)
    models = [PPO.load(args.run / name, device="cpu") for name in ("selected.zip", "latest.zip")]
    early, late = map(deterministic_driver, models)
    summary, trace, replay = [], [], []
    for track in TEST_TRACKS:
        runs = []
        for start in ((0, 0), *TEST_STARTS):
            for label, model, probe, switch in (("Early", early, late, None),
                                                ("Final", late, early, None),
                                                ("Final to early after gate 1", late, early, early),
                                                ("Early to final after gate 1", early, late, late)):
                result, frames = drive(track, start, model, probe, 1 if switch else None, switch)
                summary.append(dict(track=track, driver=label, angle=start[0], offset=start[1], **result))
                if switch is None:
                    trace.extend(dict(track=track, driver=label, angle=start[0], offset=start[1], **f)
                                 for f in frames)
                if start == (0, 0):
                    runs.append(dict(result, driver=label, outcome="Crash" if result["crashed"] else "Time limit",
                                     seconds=result["steps"]/60,
                                     frames=[[round(f[k], 3) for k in ("x", "y", "heading", "speed")]
                                             for f in frames]))
        from multitrack import course
        from layouts import build_layout
        layout = build_layout(course(track))
        replay.append(dict(title=layout.title, outer=layout.OUTER_VERTICES, inner=layout.INNER_POLYGONS,
                           gates=layout.CHECKPOINTS, runs=runs))
    args.out.mkdir(parents=True)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "telemetry.csv", trace)
    write_csv(args.out / "control_swaps.csv", control_swaps(early, late))
    template = (ROOT / "tracks/transfer_replay.html").read_text(encoding="utf-8")
    (args.out / "replay.html").write_text(template.replace("__REPLAY_DATA__", json.dumps(replay)),
                                       encoding="utf-8")
    for track in TEST_TRACKS:
        for label in dict.fromkeys(r["driver"] for r in summary):
            rows = [r for r in summary if r["track"] == track and r["driver"] == label
                    and (r["angle"], r["offset"]) != (0, 0)]
            print(track, label, sum(r["clean"] for r in rows), "/ 20 clean",
                  "median gates", median(r["gates"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
