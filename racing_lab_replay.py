"""Review a recorded benchmark run or race it with the same starting conditions."""
import argparse
import json
from pathlib import Path

import pygame

from camera import Camera
from car import Car
from configs import FIXED_DT
from multitrack import place
from physics import CarPhysics
from racing_env import RacingEnv
from racing_lab import circuit
from wall_contact import CollisionPhysics, body_of


def best_lap_start(result):
    ticks = result["lap_ticks"] or []
    laps = list(zip([0, *ticks], ticks))
    return min(laps, key=lambda pair: pair[1] - pair[0])[0] if laps else 0


def clip_time(ticks):
    return f"{ticks*FIXED_DT:.2f} s"


def session(path, race):
    tape = json.loads(Path(path).read_text(encoding="utf-8"))
    result, frames = tape["result"], tape["frames"]
    physics = CarPhysics(**tape["physics"])
    layout = circuit(tape["track_key"])
    env = RacingEnv(layout, physics=physics, max_steps=tape["horizon"],
                    recoverable_walls=tape["recoverable"], collision=CollisionPhysics(**tape["collision"]))
    ghost = Car(0, 0, 0, None, physics)

    def reset():
        env.reset()
        place(env.car, result["heading_deg"], result["offset_px"])
        env.car.speed = result["start_px_s"]
        env.progress = env._progress()
        return 0, race, False

    pygame.init()
    try:
        screen = pygame.display.set_mode((1100, 760), pygame.RESIZABLE)
        pygame.display.set_caption(f"{'Ghost race' if race else 'Replay'} · {result['test_id']}")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 24)
        headline = pygame.font.Font(None, 32)
        tick, paused, crashed = reset()
        end = len(frames)-1
        race_end = tape["horizon"]
        gates = 0
        while True:
            restart = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        tick, paused, crashed = reset()
                        restart = True
                    elif not race and event.key == pygame.K_b:
                        tick = best_lap_start(result)
                        restart = True
                    elif not race and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        step = -60 if event.key == pygame.K_LEFT else 60
                        tick = max(0, min(end, tick+step))
                        restart = True
            stop_tick = race_end if race else end
            if not paused and not crashed and tick < stop_tick and not restart:
                if race:
                    keys = pygame.key.get_pressed()
                    throttle = int(keys[pygame.K_w] or keys[pygame.K_UP])-int(keys[pygame.K_s] or keys[pygame.K_DOWN])
                    steering = int(keys[pygame.K_a] or keys[pygame.K_LEFT])-int(keys[pygame.K_d] or keys[pygame.K_RIGHT])
                    _, _, crashed, _, _ = env.step((throttle, steering))
                tick += 1
            ghost.x, ghost.y, ghost.angle, impacts = frames[min(tick, end)]
            width, height = screen.get_size()
            view = screen.subsurface((0, 0, width, max(1,height-109)))
            camera = Camera.for_track(env.track, view.get_size())
            camera.draw(view, env.track, env.car if race else ghost, [])
            if race and (tick <= end or end == race_end):
                start, finish, radius = body_of(ghost)
                color = "#f9cb76"
                scale = max(2, round(radius*camera.zoom))
                for point in (start, finish):
                    pygame.draw.circle(view, color, camera.point(point), scale, 2)
                pygame.draw.line(view, color, camera.point(start), camera.point(finish), 2)
            screen.fill("#101e20", (0,view.get_height(),width,109))
            y = view.get_height()+8

            def write(text, line, large=False, color="#edf8f3"):
                screen.blit((headline if large else font).render(text, True, color), (16, y+line))

            write(f"{result['test_id']} · {result['driver']} · {result['start']}", 0, True)
            if race:
                gates = env.car.laps*tape["gates_per_lap"]+env.car.next_checkpoint
                state = "Crashed" if crashed else "Finished" if tick == race_end else "Paused" if paused else "Racing"
                personal = f"{env.car.best_lap:.3f} s" if env.car.best_lap is not None else "—"
                write(f"{state} · Clock {clip_time(tick)} · You {gates} gates, best lap {personal}"
                      f" · Ghost target {result['gates']} gates", 36)
                write("WASD or arrows to drive · Space start/pause · R restart · Esc close", 68, color="#b7d1c8")
            else:
                best = f"{result['best_s']:.3f} s" if result["best_s"] is not None else "—"
                write(f"{clip_time(tick)} / {clip_time(end)} · Best lap {best} · Final gates {result['gates']}"
                      f" · Impacts so far {impacts}", 36)
                write("Space pause · B jump to fastest lap · Left/right seek · R restart · Esc close", 68,
                      color="#b7d1c8")
            pygame.display.flip()
            clock.tick(round(1/FIXED_DT))
    finally:
        env.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--race", action="store_true")
    args = parser.parse_args()
    session(args.file, args.race)


if __name__ == "__main__":
    main()
