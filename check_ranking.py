"""Audit individual starts, never pooled averages."""
import csv
from pathlib import Path
from ast import literal_eval
from itertools import product

STARTS = ((0,0),(-5,0),(5,0),(0,-10),(0,10))


def audit(path, seeds, names=("Reference","Clean","Contact")):
    keys = set(product(seeds,STARTS,names))
    records = {}
    with Path(path).open(newline="") as file:
        for row in csv.DictReader(file):
            if row["driver"] not in names:
                continue
            key = int(row["seed"]), (int(row["heading"]),int(row["lateral"])), row["driver"]
            if key not in keys or key in records:
                raise ValueError(f"Unexpected or duplicate start {key}")
            records[key] = row
    if keys != records.keys():
        raise ValueError(f"Missing {keys-records.keys()}")
    failures = []
    for seed,start in product(seeds,STARTS):
        rows = [records[seed,start,name] for name in names]
        laps = [literal_eval(row["lap_ticks"]) for row in rows]
        horizons = {int(row["ticks"]) for row in rows}
        if len(horizons)!=1 or any(row["crashed"]!="False" for row in rows) or min(map(len,laps))<2:
            failures.append((seed,start,"incomplete"))
            continue
        if any(int(row["contact_ticks"]) for row in rows[:2]) or not (
                int(rows[2]["impacts"]) and float(rows[2]["energy_lost"])>0):
            failures.append((seed,start,"contact"))
        metrics = {"gates":[-int(row["gates"]) for row in rows],
                   "two laps":[ticks[1] for ticks in laps],
                   "best lap":[min(b-a for a,b in zip([0]+ticks,ticks)) for ticks in laps]}
        for name,(ref,clean,contact) in metrics.items():
            if not ref>clean>contact:
                failures.append((seed,start,name,ref,clean,contact))
    return failures


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(920,924)))
    parser.add_argument("--ppo",action="store_true")
    args = parser.parse_args()
    kwargs = {"names":("Reference","Clean PPO","Contact PPO")} if args.ppo else {}
    errors = audit(args.file,args.seeds,**kwargs)
    for error in errors:
        print(error)
    print(len(args.seeds)*len(STARTS)-len({e[:2] for e in errors}), "matched starts passed of",len(args.seeds)*len(STARTS))
    raise SystemExit(bool(errors))
