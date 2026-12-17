"""Compare frozen figure-eight drivers on original or customized circuits."""
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path

import torch

from layouts import NEW_TRACKS, TrackSettings, build_layout, Setup
from physics import AGILE, STANDARD
from ppo_evaluation import DEVELOPMENT_STARTS
from trials import ROOT, NAMES, Attempt, add_models, load_driver


def scenarios(args):
    if args.preset:
        yield "Custom", Setup.load(args.preset)
        return
    for key in NEW_TRACKS:
        original = TrackSettings(key)
        if args.matrix:
            enlarged = TrackSettings.enlarged(key)
            yield "Enlarged / Standard", Setup(enlarged)
            yield "Enlarged / Agile", Setup(enlarged, AGILE)
            yield "Original / Agile", Setup(original, AGILE)
        yield "Original / Standard", Setup(original)
    yield "Figure eight", Setup(TrackSettings("figure_eight"))


def measure(setup, driver, model, angle, dy):
    attempt = Attempt(setup, driver, model, angle, dy)
    frames = [attempt.pose()] if (angle, dy) == (0, 0) else None
    try:
        while not attempt.outcome:
            attempt.step()
            if frames is not None:
                frames.append(attempt.pose())
        row = dict(track=setup.track.key, driver=NAMES[driver], angle_deg=angle,
                   offset_y_px=dy, **attempt.metrics(), scale=setup.track.scale,
                   road_width=setup.track.width, **asdict(setup.car))
        return row, frames
    finally:
        attempt.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_models(parser)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--matrix", action="store_true", help="Compare two cars and two layouts")
    modes.add_argument("--preset", type=Path, help="Evaluate a saved tuning setup")
    parser.add_argument("--out", type=Path, required=True, help="New directory for CSV and replay")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory.")

    torch.set_num_threads(1)
    drivers = {key: load_driver(args, key) for key in ("ppo", "fitness", "fastest")}
    rows, replay, references = [], [], []
    for label, setup in scenarios(args):
        layout = build_layout(setup.track)
        title = getattr(layout, "title", setup.track.key.replace("_", " ").title())
        runs = []
        for driver, model in drivers.items():
            for angle, dy in DEVELOPMENT_STARTS:
                result, frames = measure(setup, driver, model, angle, dy)
                rows.append(dict(experiment=label, **result))
                if frames is not None:
                    runs.append(dict(result, frames=frames))
        if args.matrix and setup.car == STANDARD and setup.track.scale > 1:
            result, frames = measure(setup, "reference", None, 0, 0)
            if result["laps"] < 2 or result["outcome"] != "Time limit":
                raise ValueError(f"Reference failed on {title}")
            references.append(result)
            runs.append(dict(result, frames=frames))
        replay.append(dict(title=f"{title} · {label}" if title != label else label,
                           outer=layout.OUTER_VERTICES, inner=layout.INNER_POLYGONS,
                           gates=layout.CHECKPOINTS, runs=runs))
        print(title, label, flush=True)

    template = (ROOT / "tracks/transfer_replay.html").read_text(encoding="utf-8")
    args.out.mkdir(parents=True)
    for filename, table in (("benchmark.csv", rows), ("reference.csv", references)):
        if table:
            with (args.out / filename).open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    (args.out / "replay.html").write_text(template.replace(
        "__REPLAY_DATA__", json.dumps(replay, separators=(",", ":"))), encoding="utf-8")
    print(f"Wrote {len(rows)} attempts and {len(replay)} comparisons to {args.out}")


if __name__ == "__main__":
    main()
