"""Benchmark a trusted checkpoint. Without options, run the 60 demo cases."""
import argparse
import csv
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import torch

from ppo_driver import DriverEnv, TRACKS, restore
from ppo_evaluation import DEVELOPMENT_STARTS, TRACE_COLUMNS, episode, summarize


GRIDS = {
    "original": tuple(product([0, -5, 5, -3, 3], [0, -10, 10])),
    "development": DEVELOPMENT_STARTS,
    "validation": tuple(product([-4, -2, 2, 4], [-15, -5, 0, 5, 15])),
}


def benchmark(model, track, starts, limits, out, trace_path=None):
    if trace_path is not None and trace_path.resolve() == out.resolve():
        raise ValueError("Trace and summary require separate paths.")
    for path in (out, trace_path):
        if path is not None and path.exists():
            raise FileExistsError(f"Choose a new output path. {path} already exists.")

    with ExitStack() as stack:
        env = DriverEnv(TRACKS[track])
        stack.callback(env.close)
        trace = None
        if trace_path is not None:
            trace = csv.writer(stack.enter_context(trace_path.open("x", newline="")))
            trace.writerow(TRACE_COLUMNS)
        rows = []
        for limit in limits:
            group = [episode(model, env, a, y, limit, trace) for a, y in starts]
            print(limit or "unassisted", f"({len(group)} starts)", summarize(group),
                  "overrides", sum(r["overrides"] for r in group), flush=True)
            rows.extend(group)
        with out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, default="figure_eight")
    parser.add_argument("--model", type=Path, default=Path("demo.zip"))
    parser.add_argument("--out", type=Path, default=Path("benchmark.csv"))
    parser.add_argument("--trace", type=Path, help="Optional per-frame CSV")
    poses = parser.add_mutually_exclusive_group()
    poses.add_argument("--grid", choices=GRIDS, default="original")
    poses.add_argument("--start", type=int, nargs=2, action="append",
                       metavar=("ANGLE", "DY"), help="Degrees and pixels, repeatable")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--unassisted", action="store_true")
    limits.add_argument("--threshold", type=int, action="append",
                        help="Suppress positive throttle at this speed (0 disables), repeatable")
    args = parser.parse_args()
    thresholds = args.threshold or ([0] if args.unassisted or args.grid == "validation"
                                    else [0, 350, 400, 450])
    if min(thresholds) < 0 or (args.grid == "validation" and thresholds != [0]):
        parser.error("Use nonnegative thresholds. Validation must be unassisted.")
    torch.set_num_threads(1)
    try:
        model = restore(args.model, args.track)
        benchmark(model, args.track, args.start or GRIDS[args.grid],
                  thresholds, args.out, args.trace)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
