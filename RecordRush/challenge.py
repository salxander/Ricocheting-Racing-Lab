"""Record Rush rules. All times are whole 60 Hz simulation ticks."""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import secrets

from car import Car
from telemetry import Trace
from surfaces import CATALOG, BUDGET, points, valid_patch
import obstacles
from perception import Reaction
from garage import CATALOGS
from configs import FIXED_DT
from rivals import BASE, LOW, HIGH, LineDriver, equipment, search
from wall_contact import WallContact

DURATION = 3600
TRACK_PRICE = 90
REVERSE_PRICE = 150
SAVE = Path(__file__).resolve().parent / "save" / "career.json"


@dataclass
class Career:
    version: int = 2
    cash: int = 0
    unlocked: int = 0
    wins: list = field(default_factory=lambda: [0]*4)
    garage: list = field(default_factory=lambda: [[], []])
    equipped: list = field(default_factory=lambda: ["stock","stock"])
    reverse_owned: bool = False
    reverse_on: bool = False
    pinch: bool = False
    hard: bool = False
    records: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)
    muted: bool = False
    rounds: int = 0
    tools: list = field(default_factory=list)
    edits: list = field(default_factory=lambda: [[],[]])
    discoveries: dict = field(default_factory=dict)
    tactics: dict = field(default_factory=dict)
    reviews: dict = field(default_factory=dict)

    @property
    def patches(self):
        return tuple(sorted(map(tuple,self.edits[int(self.hard)])))

    def buy_tool(self, key):
        if key in self.tools or self.cash < CATALOG[key].price:
            return False
        self.cash -= CATALOG[key].price
        self.tools.append(key)
        return True

    def apply_edits(self, patches):
        if points(patches)>BUDGET or obstacles.cost(patches)>obstacles.LIMIT or any(not valid_patch(p) or p[0] not in self.tools for p in patches):
            raise ValueError("Invalid placements")
        if self.patches != tuple(sorted(map(tuple,patches))):
            self.edits[int(self.hard)] = [list(p) for p in patches]
            for i in range(4):
                self.discoveries.pop(f"{i}/{int(self.hard)}",None)

    @property
    def setup(self):
        base = (*self.equipped,self.hard)
        return (*base,True) if self.reverse_on else base

    @property
    def key(self):
        return self.base_key + ("-reverse" if self.reverse_on else "")

    @property
    def base_key(self):
        car, walls, hard = self.setup[:3]
        if self.patches:
            return f"{car}-{walls}-{int(hard)}-" + json.dumps(self.patches,separators=(",",":"))
        # Original combinations keep their record and rival memory keys.
        if car in ("stock","braker") and walls in ("stock","polish"):
            return f"{int(car=='braker')}{int(walls=='polish')}{int(hard)}"
        return f"{car}-{walls}-{int(hard)}"

    def equip(self, slot, key):
        item = CATALOGS[slot][key]
        if key != "stock" and key not in self.garage[slot]:
            if self.cash < item.price:
                return False
            self.cash -= item.price
            self.garage[slot].append(key)
        self.equipped[slot] = key
        return True

    def toggle_reverse(self):
        if not self.reverse_owned:
            if self.cash < REVERSE_PRICE:
                return False
            self.cash -= REVERSE_PRICE
            self.reverse_owned = True
        self.reverse_on = not self.reverse_on
        return True

    def toggle_track(self):
        if not self.pinch:
            if self.cash < TRACK_PRICE:
                return
            self.cash -= TRACK_PRICE
            self.pinch = True
        self.hard = not self.hard

    @classmethod
    def read(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data,dict):
            raise ValueError("Invalid career")
        if data.get("version")==1:
            legacy = data.pop("owned", [False]*3)
            if not isinstance(legacy,list) or len(legacy)!=3 or not all(type(x) is bool for x in legacy):
                raise ValueError("Invalid upgrades")
            choices = ["braker" if legacy[0] else "stock","polish" if legacy[1] else "stock"]
            data.update(version=2, pinch=legacy[2], equipped=choices,
                        garage=[[k] if k!="stock" else [] for k in choices])
        if isinstance(data.get("wins"),list) and len(data["wins"])==3:
            data["wins"].append(0)
            if data["wins"][2]:
                data["unlocked"]=3
        c = cls(**data)
        valid = (c.version == 2 and type(c.cash) is int and c.cash >= 0
                 and type(c.unlocked) is int and c.unlocked in range(4)
                 and type(c.rounds) is int and c.rounds >= 0
                 and isinstance(c.wins,list) and len(c.wins)==4
                 and isinstance(c.garage,list) and isinstance(c.equipped,list)
                 and len(c.garage)==len(c.equipped)==2
                 and all(isinstance(items,list) and all(k in catalog for k in items)
                         and (key=="stock" or key in items)
                         for items,key,catalog in zip(c.garage,c.equipped,CATALOGS))
                 and all(type(x) is bool for x in (c.pinch,c.hard,c.muted,c.reverse_owned,c.reverse_on))
                 and (not c.reverse_on or c.reverse_owned)
                 and (not c.hard or c.pinch)
                 and all(type(x) is int and x >= 0 for x in c.wins)
                 and isinstance(c.records, dict) and isinstance(c.memory, dict)
                 and all(type(x) is int and x > 0 for x in c.records.values()))
        if not valid:
            raise ValueError("Invalid career")
        if (not isinstance(c.tools,list) or any(k not in CATALOG for k in c.tools)
                or not isinstance(c.edits,list) or len(c.edits)!=2
                or any(not isinstance(d,dict) for d in (c.discoveries,c.tactics,c.reviews))):
            raise ValueError("Invalid editor data")
        for patches in c.edits:
            if (not isinstance(patches,list) or any(not valid_patch(p) or p[0] not in c.tools for p in patches)
                    or points(patches)>BUDGET or obstacles.cost(patches)>obstacles.LIMIT):
                raise ValueError("Invalid track edits")
        for key, params in c.memory.items():
            level = int(key.split("/")[0])
            if level not in range(4) or len(params) != 6 or not all(
                    math.isfinite(x) and a <= x <= b
                    for x, a, b in zip(params, LOW[level], HIGH[level])):
                raise ValueError("Invalid rival")
        return c

    @classmethod
    def load(cls, path=SAVE):
        for candidate in (path, path.with_suffix(".bak")):
            try:
                return cls.read(candidate)
            except (ValueError, TypeError, OSError, OverflowError):
                continue
        return cls()

    def save(self, path=SAVE):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(asdict(self), indent=2)
        temp = path.with_suffix(".tmp")
        for dest in (path, path.with_suffix(".bak")):
            temp.write_text(data, encoding="utf-8")
            temp.replace(dest)


class Vehicle:
    def __init__(self, track, physics, collision):
        self.track = track
        self.car = Car(*track.starting_position, track.starting_angle, None, physics)
        self.wall = WallContact(track, collision)
        self.ticks = 0
        self.last = None
        self.trace = Trace()
        self.completed = None
        self.object_hits = 0

    def move(self, controls):
        self.ticks += 1
        hit = self.wall.step(self.car, *controls, FIXED_DT)
        if hit and hit["new_contact"] and "obstacle" in hit:
            self.object_hits += 1
        crossed = self.car.check_checkpoint(self.track.checkpoints, self.wall.path if hit else None)
        self.trace.sample(self.car, self.ticks, controls[0], hit, crossed)
        if crossed:
            if self.car.next_checkpoint == 0:
                self.wall.reset_objects()
                self.completed = self.trace.result()
                self.trace = Trace()
                self.last, self.ticks = self.ticks, 0
                return self.last


class Round:
    def __init__(self, career, level, pool=None, *, test_setup=None):
        self.profile, self.level, self.pool = career, level, pool
        self.setup = career.setup if test_setup is None else test_setup
        self.world = equipment(self.setup)
        self.patches = career.patches
        self.world[0].patches = self.patches
        self.player, self.bot = Vehicle(*self.world), Vehicle(*self.world)
        self.memory_key = f"{level}/{career.key}"
        fallback = career.memory.get(str(level), BASE[level]) if self.patches else BASE[level]
        self.params = tuple(career.memory.get(self.memory_key, fallback))
        self.driver = LineDriver(self.world[0].layout, self.params, self.world[1])
        self.discovery_key = f"{level}/{int(career.hard)}"
        self.tactic = career.tactics.get(self.memory_key,1.)
        self.driver.tactic = self.tactic
        self.reaction = None
        self.seen = set()
        if test_setup is None or self.patches or not test_setup.instant or level==3:
            prior = set(map(tuple,career.discoveries.get(self.discovery_key,[])))
            known = self.patches if level==3 else prior.intersection(self.patches)
            self.reaction = Reaction(level,self.driver,self.patches,known, bool(test_setup and test_setup.instant))
            self.seen = self.reaction.seen
        self.phase = "practice"
        self.left = DURATION
        self.best = self.target = None
        self.closed = False
        self.future = None
        self.changes = self.late = self.tries = 0
        self.error = False
        self.won = False
        self.watching = False
        self.rate = level + 1
        self.traces = [None,None]

    @property
    def earned(self):
        return (DURATION - self.left) * self.rate // 60

    @property
    def bonus(self):
        return self.rate * 30 if self.won else 0

    def release(self):
        if self.phase == "practice" and self.best:
            self.phase = "defend"
            self.schedule()

    def schedule(self):
        if self.pool and not self.error:
            # Re-evaluate the last learned line when equipment or course changes.
            seed = secrets.randbits(32)
            parent = self.params
            if not self.bot.car.laps and self.memory_key not in self.profile.memory:
                parent = tuple(self.profile.memory.get(str(self.level), parent))
            self.future = self.pool.submit(search, self.setup, self.level, parent, seed,
                                           tuple(sorted(self.seen)), self.tactic)

    def change_line(self):
        if self.future is None:
            return
        if not self.future.done():
            self.late += 1
            return
        try:
            params = self.future.result()
        except Exception as exc:
            print("Rival search failed:", exc)
            self.error = True
        else:
            tactic = self.tactic
            if len(params)==2:
                params,tactic = params
            if self.params != params or tactic!=self.tactic:
                self.driver = LineDriver(self.world[0].layout, params, self.world[1])
                self.driver.tactic = self.tactic = tactic
                if self.reaction:
                    self.reaction.driver = self.driver
                    self.driver.observe(self.seen)
                self.changes += 1
            self.profile.tactics[self.memory_key] = self.tactic
            self.params = params
            for key in (self.memory_key, str(self.level)):
                self.profile.memory[key] = list(params)
        self.future = None
        self.schedule()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.reaction and self.left < DURATION:
            self.profile.discoveries[self.discovery_key] = [list(p) for p in sorted(self.seen)]
        if self.future:
            self.future.cancel()
            self.future = None

    def finish(self, won):
        if self.phase == "results":
            return
        self.close()
        self.won, self.phase = won, "results"
        c = self.profile
        c.rounds += 1
        c.reviews[str(int(c.hard))] = dict(level=self.level,traces=self.traces,
            changes=self.changes,seen=len(self.seen),patches=[list(p) for p in self.patches],
            best=self.best,target=self.target)
        c.cash += self.earned + self.bonus
        if won:
            c.wins[self.level] += 1
            c.unlocked = max(c.unlocked, min(3, self.level + 1))

    def watch(self):
        if self.phase == "defend":
            self.watching = True
        elif self.phase == "ready":
            self.phase = "warmup"
            self.player = Vehicle(*self.world)
            self.watching = False

    def record(self, lap):
        if not self.best or lap < self.best:
            self.traces[0] = self.player.completed
        self.best = min(self.best or lap, lap)
        c = self.profile
        c.records[c.key] = min(c.records.get(c.key, lap), lap)

    def tick(self, controls):
        if self.phase in ("ready", "results"):
            return
        lap = None if self.watching else self.player.move(controls)
        if self.phase == "warmup":
            if lap:
                self.phase = "comeback"
            return
        if lap:
            self.record(lap)
        if self.phase == "comeback":
            if lap:
                self.tries -= 1
                if lap < self.target:
                    # Rival stopped on the crossing that beat us. Its next lap
                    # starts here with the original exit velocity and position.
                    self.phase = "defend"
                    if self.left:
                        self.change_line()
                    else:
                        self.finish(True)
                elif not self.tries:
                    self.finish(False)
            return
        if self.phase == "practice":
            return
        rival = self.bot.move((self.reaction or self.driver)(None, self.bot.car))
        self.left -= 1
        if rival:
            if not self.target or rival < self.target:
                self.traces[1] = self.bot.completed
            self.target = min(self.target or rival, rival)
            if rival < self.best:
                self.phase = "ready" if self.watching else "comeback"
                self.tries = 2
                return
            if self.left:
                self.change_line()
        if not self.left:
            self.finish(True)

