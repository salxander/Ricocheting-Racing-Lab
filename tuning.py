"""Interactive setup and telemetry for a single, repeatable driving attempt."""
import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path
import re

import pygame
import torch

import configs as cfg
from camera import Camera
from layouts import NEW_TRACKS, TRACKS, TrackSettings, Setup
from physics import STANDARD, AGILE, CarPhysics
from trials import Attempt, ROOT, NAMES, load_driver, add_models

SIZE = (1240, 800)
MINT = "#6ef3bf"
TEXT = "#eef5f4"
MUTED = "#a9bcbf"
AMBER = "#ffcc74"
PRESETS = ROOT / "presets"
CIRCUITS = [*NEW_TRACKS, "figure_eight", "oval"]
# Key, label, minimum, maximum and drag increment.
FIELDS = [
    ("max_speed", "Speed cap   px/s", 100, 1200, 5),
    ("acceleration", "Acceleration   px/s²", 50, 1000, 5),
    ("brake_power", "Braking   px/s²", 50, 1500, 5),
    ("friction", "Coast drag   px/s²", 0, 500, 1),
    ("wheelbase", "Wheelbase   px", 10, 80, 1),
    ("steering", "Steering   deg", 5, 55, 0.5),
    ("grip", "Lateral grip   px/s²", 300, 4000, 10),
    ("length", "Car length   px", 15, 80, 1),
    ("width", "Car width   px", 10, 50, 1),
    ("scale", "Circuit scale", 0.5, 5, 0.05),
    ("road_width", "Road width   px", 40, 300, 1),
]


def title(key):
    return getattr(TRACKS[key], "title", key.replace("_", " ").title())


class Tuner:
    def __init__(self, args):
        self.args = args
        self.canvas = pygame.Surface(SIZE)
        self.fonts = {n: pygame.font.SysFont("arial", n, bold=n >= 20)
                      for n in (14, 16, 18, 20, 24, 30)}
        self.follow = False
        self.models = {}
        self.trail = deque(maxlen=85)
        self.buttons = []
        self.drag = self.edit = None
        self.notice = ""
        self.name = args.preset.stem if args.preset else "setup1"
        self.driver = args.driver
        self.attempt = None
        self.paused = True
        if args.preset:
            self.set_draft(Setup.load(args.preset))
        else:
            self.set_draft(Setup(TrackSettings.enlarged(args.track)
                                 if args.track in NEW_TRACKS else TrackSettings(args.track)))
        self.restart(play=False)

    def set_draft(self, setup):
        self.key = setup.track.key
        self.values = dict(asdict(setup.car), scale=setup.track.scale, road_width=setup.track.width)

    def setup(self):
        params = self.values.copy()
        track = TrackSettings(self.key, params.pop("scale"), params.pop("road_width"))
        return Setup(track, CarPhysics(**params))

    def restart(self, play=True):
        if self.driver not in self.models:
            self.models[self.driver] = load_driver(self.args, self.driver)
        attempt = Attempt(self.setup(), self.driver, self.models[self.driver])
        if self.attempt:
            self.attempt.env.close()
        self.attempt = attempt
        self.trail.clear()
        self.notice = ""
        self.paused = not play

    def toggle(self):
        if self.attempt.outcome or self.changed():
            self.restart()
        else:
            self.paused = not self.paused

    def changed(self):
        return self.driver != self.attempt.driver or self.setup() != self.attempt.setup

    def select(self, kind, delta):
        self.paused = True
        if kind == "driver":
            choices = list(NAMES)
            self.driver = choices[(choices.index(self.driver)+delta) % len(choices)]
        else:
            key = CIRCUITS[(CIRCUITS.index(self.key)+delta) % len(CIRCUITS)]
            layout = TrackSettings.enlarged(key) if key in NEW_TRACKS else TrackSettings(key)
            self.set_draft(Setup(layout, self.setup().car))
        if self.driver == "reference" and self.key not in NEW_TRACKS:
            self.driver = "manual" if kind == "track" or delta > 0 else "fastest"
        self.restart(play=False)

    def preset_path(self):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,22}", self.name):
            raise ValueError("Use 1–22 letters, digits, dashes or underscores for a preset")
        return PRESETS / (self.name + ".json")

    def save(self):
        path = self.preset_path()
        self.restart(play=False)
        PRESETS.mkdir(exist_ok=True)
        self.setup().save(path)
        self.notice = f"Saved presets/{path.name}"

    def load(self):
        setup = Setup.load(self.preset_path())
        self.set_draft(setup)
        if self.key not in NEW_TRACKS and self.driver == "reference":
            self.driver = "ppo"
        self.restart(play=False)
        self.notice = f"Loaded {self.name}"

    def cycle_files(self):
        names = sorted(p.stem for p in PRESETS.glob("*.json"))
        if not names:
            raise ValueError("Save a preset first")
        index = names.index(self.name) + 1 if self.name in names else 0
        self.name = names[index % len(names)]
        self.load()

    def text(self, value, x, y, size=16, color=TEXT, center=False):
        image = self.fonts[size].render(str(value), True, color)
        rect = image.get_rect()
        if center:
            rect.center = x, y
        else:
            rect.midleft = x, y
        self.canvas.blit(image, rect)

    def box(self, rect, color, radius=7):
        pygame.draw.rect(self.canvas, color, rect, border_radius=radius)

    def button(self, rect, label, action, primary=False):
        area = pygame.Rect(rect)
        self.box(area, MINT if primary else "#2a3a42")
        self.text(label, *area.center, 16, "#10211e" if primary else TEXT, True)
        self.buttons.append((area, action))

    def input_box(self, rect, key, value):
        area = pygame.Rect(rect)
        self.box(area, "#0c161d")
        if self.edit == key:
            value = self.buffer + "|"
            pygame.draw.rect(self.canvas, MINT, area, 1, border_radius=6)
        self.text(value, *area.center, 16, TEXT, True)
        self.buttons.append((area, lambda: self.begin_edit(key)))

    def begin_edit(self, key):
        self.paused = True
        self.edit = key
        self.buffer = self.name if key == "name" else f"{self.values[key]:g}"
        self.replace = True

    def commit_edit(self):
        key, self.edit = self.edit, None
        if key == "name":
            self.name = self.buffer
        elif key:
            _, label, low, high, _ = next(field for field in FIELDS if field[0] == key)
            value = float(self.buffer or "nan")
            if not low <= value <= high:
                raise ValueError(f"{label} must be between {low} and {high}")
            if key in ("width", "length") and not value.is_integer():
                raise ValueError("Car dimensions must be whole numbers")
            self.values[key] = int(value) if value.is_integer() else value

    def edit_key(self, event):
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.commit_edit()
        elif event.key == pygame.K_ESCAPE:
            self.edit = None
        elif event.key == pygame.K_BACKSPACE:
            self.buffer = self.buffer[:-1]
            self.replace = False
        else:
            name = self.edit == "name"
            if re.fullmatch(r"[a-zA-Z0-9_-]" if name else r"[0-9.]", event.unicode):
                self.buffer = (("" if self.replace else self.buffer) + event.unicode)[:22 if name else 7]
                self.replace = False

    def slide(self, x):
        key, _, low, high, inc = self.drag
        fraction = min(1, max(0, (x - 994) / 132))
        self.values[key] = round(low + round(fraction*(high-low)/inc)*inc, 3)
        self.paused = True

    def event(self, event, size):
        if event.type == pygame.KEYDOWN:
            self.notice = ""
            if self.edit:
                self.edit_key(event)
            elif event.key == pygame.K_SPACE:
                self.toggle()
            elif event.key == pygame.K_r:
                self.restart()
            elif event.key == pygame.K_c:
                self.follow = not self.follow
            return
        if event.type == pygame.MOUSEBUTTONUP:
            self.drag = None
        if event.type not in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            return
        x, y = [a*b/c for a, b, c in zip(event.pos, SIZE, size)]
        if event.type == pygame.MOUSEMOTION:
            if self.drag:
                self.slide(x)
            return
        if event.button != 1:
            return
        self.notice = ""
        self.commit_edit()
        for area, callback in self.buttons:
            if area.collidepoint(x, y):
                callback()
                return
        for i, field in enumerate(FIELDS):
            if self.values[field[0]] is not None and abs(y-(174+i*40)) < 17 and 984 <= x <= 1136:
                self.drag = field
                self.slide(x)
                return

    def toggle_camera(self):
        self.follow = not self.follow

    def set_layout(self, enlarged):
        track = TrackSettings.enlarged(self.key) if enlarged else TrackSettings(self.key)
        self.set_draft(Setup(track, self.setup().car))
        self.restart(play=False)

    def set_car(self, physics):
        self.values.update(asdict(physics))
        self.restart(play=False)

    def draw_controls(self):
        self.box((822, 84, 398, 696), "#19262f", 12)
        self.text("Setup", 842, 116, 24)
        self.button((959, 98, 125, 36), "Standard car", lambda: self.set_car(STANDARD))
        self.button((1094, 98, 106, 36), "Agile car", lambda: self.set_car(AGILE))
        for i, (key, label, low, high, _) in enumerate(FIELDS):
            y = 174+i*40
            value = self.values[key]
            self.text(label, 842, y, 16, MUTED)
            if value is None:
                self.text("Scales with layout", 1000, y, 16, MUTED)
                continue
            x = round(994 + 132*max(0, min(1, (value-low)/(high-low))))
            self.box((994, y-2, 132, 4), "#42575f")
            self.box((994, y-2, x-994, 4), MINT)
            pygame.draw.circle(self.canvas, MINT, (x, y), 6)
            self.input_box((1140, y-15, 60, 30), key, f"{value:g}")
        self.button((842, 604, 170, 34), "Original track", lambda: self.set_layout(False))
        if self.key in NEW_TRACKS:
            self.button((1022, 604, 178, 34), "Enlarged track", lambda: self.set_layout(True))
        self.text("Preset name", 842, 671, 16, MUTED)
        self.input_box((948, 654, 252, 34), "name", self.name)
        self.button((842, 708, 104, 44), "Save", self.save)
        self.button((956, 708, 104, 44), "Load", self.load)
        self.button((1070, 708, 130, 44), "Next preset", self.cycle_files)

    def draw(self):
        self.buttons.clear()
        self.canvas.fill("#0e171e")
        self.text("AI Racing", 24, 39, 30)
        self.text("TUNING", 184, 42, 16, MINT)
        for x, width, kind, label in [(314, 414, "track", title(self.key)),
                                       (754, 466, "driver", NAMES[self.driver])]:
            self.button((x, 20, 44, 40), "<", lambda k=kind: self.select(k, -1))
            self.button((x+width-44, 20, 44, 40), ">", lambda k=kind: self.select(k, 1))
            self.text(label, x+width//2, 40, 20, TEXT, True)
        self.draw_controls()
        run = self.attempt
        car = run.car
        viewport = self.canvas.subsurface((20, 84, 784, 428))
        camera = Camera.for_track(run.track, viewport.get_size(), car if self.follow else None)
        camera.draw(viewport, run.track, car, self.trail)
        self.box((20, 520, 784, 124), "#19262f")
        throttle, steer = car.controls
        metrics = [("Speed", f"{car.speed:.0f} px/s"), ("Throttle", f"{max(0,throttle):.0%}"),
                   ("Brake", f"{max(0,-throttle):.0%}"), ("Steering", f"{steer*car.physics.steering:+.1f}°"),
                   ("Min radius", f"{car.physics.turning_radius(car.speed):.0f} px"),
                   ("Time", f"{run.steps/60:.2f} / {run.limit/60:.1f} s"),
                   ("Next gate", f"{car.next_checkpoint+1} / {len(run.track.checkpoints)}"),
                   ("Laps", str(car.laps)), ("Current lap", f"{car.lap_time:.2f} s"),
                   ("Best lap", f"{car.best_lap:.2f} s" if car.best_lap else "—")]
        for i, (label, value) in enumerate(metrics):
            x, y = 36 + (i%5)*155, 538 + (i//5)*59
            self.text(label, x, y, 14, MUTED)
            self.text(value, x, y+24, 18, MINT if i == 0 else TEXT)
        self.button((20, 660, 188, 46), "Run" if self.paused or run.outcome else "Pause", self.toggle, True)
        self.button((218, 660, 182, 46), "Apply & restart", self.restart)
        self.button((410, 660, 190, 46), "Full track" if self.follow else "Follow car", self.toggle_camera)
        self.button((610, 660, 194, 46), "Reset setup", self.reset)
        message = self.notice or ("Pending changes · Apply & restart" if self.changed() else
                                  run.outcome or ("Paused" if self.paused else "Driving"))
        if run.overspeed:
            message += f"  ·  Above training speed for {run.overspeed/60:.2f} s"
        self.text(message[:91], 24, 733, 16, AMBER if self.notice or run.outcome or run.overspeed else MINT)
        keys = "W/S throttle & brake    A/D steer" if self.driver == "manual" else "C camera    Esc exit"
        self.text("Space run / pause    R restart    " + keys, 24, 764, 16, MUTED)

    def reset(self):
        self.set_draft(Setup(TrackSettings(self.key)))
        self.restart(play=False)

    def loop(self, window):
        clock = pygame.time.Clock()
        self.draw()
        while True:
            clock.tick(cfg.FPS)
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                                and event.key == pygame.K_ESCAPE and not self.edit):
                    return
                try:
                    self.event(event, window.get_size())
                except (OSError, ValueError) as exc:
                    self.notice = str(exc)
                    self.paused = True
            if not self.paused and not self.attempt.outcome:
                keys = pygame.key.get_pressed()
                self.attempt.step((int(keys[pygame.K_w])-int(keys[pygame.K_s]),
                                   int(keys[pygame.K_a])-int(keys[pygame.K_d])))
                self.trail.append((self.attempt.car.x, self.attempt.car.y))
            self.draw()
            pygame.transform.smoothscale(self.canvas, window.get_size(), window)
            pygame.display.flip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=NAMES, default="ppo")
    parser.add_argument("--track", choices=TRACKS, default="orlando_speedway")
    parser.add_argument("--preset", type=Path)
    add_models(parser)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    pygame.display.init()
    pygame.font.init()
    try:
        w, h = pygame.display.get_desktop_sizes()[0]
        scale = min(1, (w-30)/SIZE[0], (h-90)/SIZE[1])
        window = pygame.display.set_mode(tuple(round(x*scale) for x in SIZE), pygame.RESIZABLE)
        pygame.display.set_caption("AI Racing V2.1   /   Car and circuit tuning")
        tuner = Tuner(args)
        try:
            tuner.loop(window)
        finally:
            tuner.attempt.env.close()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    finally:
        pygame.display.quit()
        pygame.font.quit()
