"""Sample live physics at screen refresh time without slowing PPO to real time."""
import time

import pygame

import configs as cfg


def snapshot(env, crashed):
    c = env.car
    return (c.x, c.y, c.angle, c.speed, c.laps, c.next_checkpoint, crashed)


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
        self.map = pygame.transform.smoothscale(surface, (self.width-12, self.height-8))
        self.scale = self.map.get_width() / cfg.SCREEN_WIDTH
        self.gates = track.checkpoints
        self.steps, self.target, self.rollout = start, target, rollout
        self.start = start
        self.started = time.monotonic()
        self.next_frame = 0
        self.runs = [[], [], [], []]
        self.evaluation = []
        self.best = -float("inf")
        self.results = "Waiting for first update"
        self.validation = ""
        self.phase = "Training"
        self.attempts = 0

    def training_step(self, env, crashed, timeout):
        self.phase = "Training"
        self.steps += 1
        if env.steps == 1:
            self.attempts += 1
            self.runs[0] = []
        self.runs[0].append(snapshot(env, crashed))
        if self.steps % self.rollout == 0:
            self.phase = "Updating policy"
        self.refresh()
        if crashed or timeout:
            self.runs[1] = self.runs[0]

    def evaluation_step(self, env, crashed, timeout):
        self.phase = "Evaluating"
        self.evaluation.append(snapshot(env, crashed))
        self.refresh()

    def finish_evaluation(self, score):
        self.runs[2] = self.evaluation
        if score["reward"] > self.best:
            self.best = score["reward"]
            self.runs[3] = self.evaluation
        self.evaluation = []
        self.results = f"Eval {score['reward']:.1f}   /   {score['laps']} laps"

    def validation_step(self, env, crashed, timeout):
        self.phase = "Checking five starts"
        self.refresh()

    def saved(self, best, metrics):
        self.results += f"   /   Best {best:.1f}"
        if metrics:
            self.validation = f"   /   Clean {metrics['successes']}/5"
        self.phase = "Saved"
        self.next_frame = 0
        self.refresh()

    def refresh(self):
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + 1/30
        paused = False
        pause_start = None
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                                and event.key == pygame.K_ESCAPE):
                    raise KeyboardInterrupt
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
                    if paused:
                        pause_start = time.monotonic()
            self.draw(now, paused)
            if not paused:
                break
            pygame.time.wait(40)
        if pause_start is not None:
            self.started += time.monotonic() - pause_start

    def draw(self, now, paused):
        self.screen.fill("#101820")
        elapsed = max(now - self.started, 0.001)
        rate = (self.steps-self.start) / elapsed
        phase = "Paused" if paused else self.phase
        label = (f"{phase}    {self.steps:,} / {self.target:,}    "
                 f"{rate * cfg.FIXED_DT:.1f}x    Update {self.steps // self.rollout}")
        self.screen.blit(self.title.render(label, True, "#eef5fa"), (10, 6))
        self.screen.blit(self.font.render(self.results+self.validation, True, "#a9c4d2"), (10, 30))
        pygame.draw.rect(self.screen, "#69edba", (0, 51, self.screen.get_width()*self.steps/self.target, 3))
        for i in range(self.screens):
            self.panel(i, elapsed)
        footer = "Space  pause / resume      Esc  stop      Replays  4x" if self.screens > 1 else "Space  pause / resume      Esc  stop"
        self.screen.blit(self.font.render(footer, True, "#a9c4d2"), (10, self.screen.get_height()-23))
        pygame.display.flip()

    def panel(self, i, elapsed):
        x = (i % self.cols)*self.width + 6
        y = (i // self.cols)*(self.height+46) + 60
        color = self.COLORS[i]
        name = self.TITLES[i] if i else f"LIVE   /   Attempt {self.attempts}"
        self.screen.blit(self.font.render(name, True, color), (x+4, y))
        area = self.screen.blit(self.map, (x, y+20))
        run = self.runs[i]
        detail = "Waiting for a completed drive"
        if run:
            k = len(run)-1 if i == 0 else min(len(run)-1, int(elapsed*4/cfg.FIXED_DT) % (len(run)+60))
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
        self.screen.blit(self.font.render(detail, True, "#d8e6ed"), (x+4, area.bottom+3))

    def close(self):
        pygame.display.quit()
        pygame.font.quit()
