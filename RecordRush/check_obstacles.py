"""Headless V3.9 navigation checks using legal placements and normal sight."""
from challenge import Round, Career
from rivals import equipment, NAMES
from surfaces import placement, CATALOG


def scenario(hard, variant):
    track = equipment(("stock","stock",hard))[0]
    sets = [
        [("barrier",2,.38,45),("tires",5,.58,0),("cone",8,.5,0)],
        [("barrier",2,.32,0),("barrier",3,.68,90)],
        [("island",1,.5,0),("island",6,.5,0),("island",10,.5,0)],
        [("ice",3,.5,0),("gravel",7,.35,0),("boost",10,.5,0),("barrier",4,.6,90),("island",9,.44,0)],
    ]
    patches = []
    for kind,idx,t,angle in sets[variant]:
        a,b = track.checkpoints[idx]
        pos = [x*(1-t)+y*t for x,y in zip(a,b)]
        patch,error = placement(track,kind,pos,patches,angle=angle)
        if not patch:
            raise ValueError((hard,variant,kind,pos,error))
        patches.append(patch)
    return patches


def run(hard,variant,level):
    c=Career(hard=hard,pinch=hard,tools=list(CATALOG))
    c.apply_edits(scenario(hard,variant))
    r=Round(c,level)
    r.best=1
    r.release()
    r.watch()
    hits=0
    for tick in range(3600):
        r.tick((0,0))
        if r.bot.wall.clear_ticks==0:
            hits+=1
        if r.bot.car.laps==2:
            break
    return (hard,variant,NAMES[level],r.bot.car.laps,len(r.seen),hits,tick+1)


if __name__=="__main__":
    from itertools import product
    results = [run(*case) for case in product([False,True],range(4),range(4))]
    failed = [row for row in results if row[3]!=2]
    print(f"{len(results)-len(failed)}/{len(results)} completed two laps. "
          f"{sum(bool(row[5]) for row in results)} runs with wall or object contact.")
    if failed:
        raise SystemExit(f"Incomplete runs: {failed}")

