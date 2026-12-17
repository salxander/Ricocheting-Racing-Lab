"""Keep Pygame on the main thread while PPO publishes real simulation poses."""
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Condition

import pygame

import configs as cfg


def snapshot(env, crashed):
    c = env.car
    return (c.x, c.y, c.angle, c.speed, c.laps, c.next_checkpoint, crashed)


class Replay:
    """Keep the playing drive and the newest completed one, with no backlog."""

    def __init__(self):
        self.drive = ()
        self.started = 0

    def frame(self, latest, elapsed):
        step = int((elapsed - self.started) * 4 / cfg.FIXED_DT)
        # Keep the last pose visible for the original quarter-second hold.
        if not self.drive or step >= len(self.drive) + 60:
            self.drive = latest
            self.started = elapsed
            step = 0
        return self.drive, min(step, len(self.drive) - 1)


class TrainingView:
    COLORS = ("#69edba", "#81baff", "#f9cd70", "#ddadff")
    TITLES = ("LIVE", "Previous attempt", "Latest evaluation", "Best return this session")

    def __init__(self, track, screens, start, target, rollout):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("AI Racing V2   /   Accelerated PPO training")
        self.screens = screens
        self.cols = 1 if screens == 1 else 2
        rows = 2 if screens > 2 else 1
        w, h = pygame.display.get_desktop_sizes()[0]
        self.width = min(920 if screens == 1 else 650, (w-48)//self.cols,
                         int(((h-190)//rows - 46) / 0.7))
        self.height = round(self.width * 0.7)
        self.screen = pygame.display.set_mode((self.width*self.cols, (self.height+46)*rows+84))
        self.font = pygame.font.Font(None, 21)
        self.title = pygame.font.Font(None, 25)
        surface = pygame.Surface((cfg.SCREEN_WIDTH, cfg.SCREEN_HEIGHT))
        track.draw(surface)
        scaled = pygame.transform.smoothscale(surface, (self.width-12, self.height-8))
        self.scale = scaled.get_width() / cfg.SCREEN_WIDTH
        self.background = pygame.Surface(self.screen.get_size()).convert()
        self.background.fill("#101820")
        self.areas = []
        for i in range(screens):
            x = (i % self.cols)*self.width + 6
            y = (i // self.cols)*(self.height+46) + 60
            self.areas.append(self.background.blit(scaled, (x, y+20)))
            if i:
                heading = self.font.render(self.TITLES[i], True, self.COLORS[i])
                self.background.blit(heading, (x+4, y))
        footer = "Space  pause / resume      Esc  stop"
        if screens > 1:
            footer += "      Replays  4x"
        self.background.blit(self.font.render(footer, True, "#a9c4d2"),
                             (10, self.screen.get_height()-23))
        self.gates = track.checkpoints
        self.steps, self.target, self.rollout = start, target, rollout
        self.start = start
        self.started = time.monotonic()
        self.condition = Condition()
        self.paused_at = None
        self.stopping = False
        self.replays = [Replay() for _ in range(screens - 1)]
        self.runs = [[], [], [], []]
        self.evaluation = []
        self.best = -float("inf")
        self.results = "Waiting for first update"
        self.validation = ""
        self.phase = "Training"
        self.attempts = 0

    def run(self, train):
        """Only the worker touches the model. Only the main thread draws."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="PPO") as pool:
            worker = pool.submit(train)
            interval = 1 / cfg.FPS
            deadline = time.monotonic()
            try:
                while True:
                    self.process_events()
                    finished = worker.done()
                    self.draw(self.paused_at or time.monotonic(), self.paused_at is not None)
                    if finished:
                        return worker.result()
                    # Pace only the window. Never queue extra frames after a stall.
                    deadline = max(deadline + interval, time.monotonic())
                    time.sleep(max(0, deadline - time.monotonic()))
            finally:
                # Release a paused worker before the executor waits for it.
                with self.condition:
                    self.stopping = True
                    self.condition.notify_all()

    def process_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                            and event.key == pygame.K_ESCAPE):
                raise KeyboardInterrupt
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                with self.condition:
                    now = time.monotonic()
                    if self.paused_at is None:
                        self.paused_at = now
                    else:
                        self.started += now - self.paused_at
                        self.paused_at = None
                        self.condition.notify_all()

    def _wait_until_playing(self):
        # Called with the condition held at simulation step boundaries.
        while self.paused_at is not None and not self.stopping:
            self.condition.wait()
        if self.stopping:
            raise KeyboardInterrupt

    def training_step(self, env, crashed, timeout):
        with self.condition:
            self._wait_until_playing()
            self.steps += 1
            if env.steps == 1:
                self.attempts += 1
                self.runs[0] = []
            self.runs[0].append(snapshot(env, crashed))
            if crashed or timeout:
                self.runs[1] = self.runs[0]
            self.phase = "Training" if self.steps % self.rollout else "Updating policy"

    def evaluation_step(self, env, crashed, timeout):
        with self.condition:
            self._wait_until_playing()
            self.phase = "Evaluating"
            if self.screens >= 3:
                self.evaluation.append(snapshot(env, crashed))

    def finish_evaluation(self, score):
        with self.condition:
            self.runs[2] = self.evaluation
            if score["reward"] > self.best:
                self.best = score["reward"]
                self.runs[3] = self.evaluation
            self.evaluation = []
            self.results = f"Eval {score['reward']:.1f}   /   {score['laps']} laps"

    def validation_step(self, env, crashed, timeout):
        with self.condition:
            self._wait_until_playing()
            self.phase = "Checking five starts"

    def saved(self, best, metrics):
        with self.condition:
            self._wait_until_playing()
            self.results += f"   /   Best {best:.1f}"
            if metrics:
                self.validation = f"   /   Clean {metrics['successes']}/5"
            self.phase = "Saved"

    def draw(self, now, paused):
        # The live list only grows. Pin its end index while taking the snapshot.
        # Completed drives never change, so drawing needs no lock or deep copy.
        with self.condition:
            steps, attempts = self.steps, self.attempts
            phase = "Paused" if paused else self.phase
            results = self.results + self.validation
            runs = self.runs.copy()
            live_index = len(runs[0]) - 1
        self.screen.blit(self.background, (0, 0))
        elapsed = max(now - self.started, 0.001)
        rate = (steps-self.start) / elapsed
        label = (f"{phase}    {steps:,} / {self.target:,}    "
                 f"{rate * cfg.FIXED_DT:.1f}x    Update {steps // self.rollout}")
        self.screen.blit(self.title.render(label, True, "#eef5fa"), (10, 6))
        self.screen.blit(self.font.render(results, True, "#a9c4d2"), (10, 30))
        pygame.draw.rect(self.screen, "#69edba", (0, 51, self.screen.get_width()*steps/self.target, 3))
        name = f"LIVE   /   Attempt {attempts}"
        self.screen.blit(self.font.render(name, True, self.COLORS[0]), (10, 60))
        self.panel(0, runs[0], live_index)
        for i, replay in enumerate(self.replays, 1):
            self.panel(i, *replay.frame(runs[i], elapsed))
        pygame.display.flip()

    def panel(self, i, run, k):
        color = self.COLORS[i]
        area = self.areas[i]
        detail = "Waiting for a completed drive"
        if k >= 0:
            px, py, angle, speed, laps, gate, crashed = run[k]

            def point(a, b):
                return area.x + a*self.scale, area.y + b*self.scale

            a, b = self.gates[gate]
            pygame.draw.line(self.screen, color, point(*a), point(*b), 2)
            trail = [point(f[0], f[1]) for f in run[max(0,k-55):k+1]]
            if len(trail) > 1:
                pygame.draw.lines(self.screen, color, False, trail, 2)
            pos = pygame.Vector2(point(px, py))
            corners = [pos + pygame.Vector2(a, b).rotate(-angle)*self.scale
                       for a, b in ((23, 0), (-17, -12), (-10, 0), (-17, 12))]
            pygame.draw.polygon(self.screen, "#ff665c" if crashed else color, corners)
            detail = f"{speed:.0f} px/s    Gate {gate+1}    Laps {laps}    {(k+1)*cfg.FIXED_DT:.1f} s"
            if crashed:
                detail += "    Crash"
        self.screen.blit(self.font.render(detail, True, "#d8e6ed"), (area.x+4, area.bottom+3))

    def close(self):
        pygame.display.quit()
        pygame.font.quit()
