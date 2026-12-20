"""One real-time defence against Ricochet, with offscreen graphics and no career writes."""
import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from game import Game, pg
from editor import MAP
from challenge import Career
from surfaces import CATALOG


def run():
    pg.init()
    with ProcessPoolExecutor(max_workers=1) as pool, patch.object(Career, "load", return_value=Career()), patch.object(Career, "save"):
        game = Game(pool)
        game.c.tools = list(CATALOG)
        game.action("editor")
        for i,kind in enumerate(("boost","ice","gravel","sticky")):
            a,b=game.editor.track.checkpoints[2+i*3]
            pos = a if kind=="sticky" else ((a[0]+b[0])/2,(a[1]+b[1])/2)
            x,y = game.editor.cam.point(pos)
            game.action("edit "+kind)
            game.editor.click((MAP[0]+x,MAP[1]+y))
        for i,kind in enumerate(("barrier","tires","cone")):
            game.action("edit "+kind)
            a,b=game.editor.track.checkpoints[1+i*3]
            pos = (.60*a[0]+.40*b[0],.60*a[1]+.40*b[1])
            x,y = game.editor.cam.point(pos)
            game.editor.click((MAP[0]+x,MAP[1]+y))
        game.action("edit apply")
        assert len(game.c.patches)==7
        game.live_lines=True
        game.start(2)
        r = game.r
        r.best = 1  # Force a full-length performance sample.
        game.draw()
        r.release()
        r.watch()
        clock = pg.time.Clock()
        start = last = perf_counter()
        ticks = 0
        while r.phase == "defend":
            clock.tick(60)
            now = perf_counter()
            game.frames.append(1000*(now-last))
            last = now
            while ticks < int(60*(now-start)) and r.phase == "defend":
                game.step((0,0))
                ticks += 1
            game.draw()
        print(f"{len(game.frames)/(now-start):.1f} FPS offscreen, {ticks} ticks, {r.bot.car.laps} laps, "
              f"{r.changes} changes, {r.target} best ticks")
        assert ticks == 3600 and not r.error and r.bot.car.laps > 1 and len(r.seen)==7
    pg.quit()


if __name__ == "__main__":
    run()

