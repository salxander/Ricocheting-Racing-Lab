"""Personal driving experiments, independent of career data."""
from dataclasses import asdict, dataclass, field
import json

from garage import CATALOGS
from surfaces import valid_patch
from challenge import SAVE, Vehicle, Round, Career
from rivals import TestSetup, equipment, search, NAMES
from datetime import datetime
from physics import CarPhysics, STANDARD
from wall_contact import CollisionPhysics, DEFAULT_COLLISION

FILE = SAVE.with_name("test-settings.json")
FIELDS = {
    "max_speed": ("Top speed", 200, 1000, 25, "px/s", "Caps speed on straights."),
    "acceleration": ("Acceleration", 100, 900, 25, "px/s²", "How quickly you gain speed."),
    "brake_power": ("Brakes", 100, 1200, 25, "px/s²", "Higher values shorten stops."),
    "friction": ("Coasting drag", 0, 250, 5, "px/s²", "Slows you when you lift off."),
    "steering": ("Steering angle", 5, 40, 1, "°", "Higher means tighter slow turns."),
    "slow_turn_reduction": ("Low-speed cut", 0, 95, 5, "%", "Reduces steering at low speed."),
    "grip": ("Cornering grip", 400, 3000, 50, "px/s²", "Limits turning at high speed."),
    "wheelbase": ("Wheelbase", 15, 60, 1, "px", "Longer means wider turns."),
    "length": ("Body length", 32, 60, 2, "px", "Changes the rounded hitbox."),
    "width": ("Body width", 12, 30, 2, "px", "Wider cars leave less clearance."),
    "wall_restitution": ("Bounce", 0, 1, .05, "", "Higher gives stronger rebounds."),
    "wall_friction": ("Wall friction", 0, 1, .02, "", "Lower keeps speed in scrapes."),
    "wall_slip_decay": ("Slide damping", 0, 30, 1, "/s", "Higher ends sliding sooner."),
    "wall_spin_decay": ("Spin damping", 0, 30, 1, "/s", "Higher stops rotation sooner."),
}
FIELDS.update({
    "reverse_speed": ("Reverse speed", 0, 250, 25, "px/s", "Hold brake at rest to back up."),
    "slow_turn_limit": ("Turn rate limit", 0, 720, 15, "°/s", "Caps rotation at low speed."),
    "steering_response": ("Response time", 0, .6, .05, "s", "Time to reach full steering."),
    "full_steering_speed": ("Full steering speed", 150, 1000, 25, "px/s", "Speed where cut and cap end."),
})
TABS = (("max_speed", "acceleration", "brake_power", "friction", "grip", "reverse_speed"),
        ("wheelbase", "length", "width", "wall_restitution", "wall_friction", "wall_slip_decay", "wall_spin_decay"),
        ("steering","slow_turn_reduction","slow_turn_limit","steering_response","full_steering_speed"))
DEFAULTS = {**asdict(STANDARD), **{"wall_"+k:v for k,v in asdict(DEFAULT_COLLISION).items()}}


def upgrade_settings(values):
    values.setdefault("reverse_speed",0)
    for key in TABS[2][1:]:
        values.setdefault(key, DEFAULTS[key])


def adjust(key, value):
    _, low, high, step, *_ = FIELDS[key]
    value = min(high, max(low, value))
    return round(low + round((value-low)/step)*step, 3)


def load_settings(path=FILE):
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            upgrade_settings(raw)
        return {k:adjust(k, raw[k]) for k in DEFAULTS}
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return DEFAULTS.copy()


def save_settings(values, path=FILE):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    tmp.replace(path)


def garage_values(slot,key):
    prefix = "wall_" if slot else ""
    return {prefix+k:v for k,v in asdict(CATALOGS[slot][key].physics).items() if k!="reverse_speed"}


def garage_key(values,slot):
    return next((key for key in CATALOGS[slot] if all(values[k]==v for k,v in
                garage_values(slot,key).items())),None)


@dataclass
class TestCourse:
    """Separate editor data. No money, inventory or career file references."""
    hard: bool = False
    instant: bool = True
    edits: list = field(default_factory=lambda:[[],[]])

    @property
    def patches(self):
        return tuple(sorted(map(tuple,self.edits[int(self.hard)])))

    @property
    def title(self):
        return "The Pinch" if self.hard else "Classic"

    def snapshot(self):
        return dict(hard=self.hard,instant=self.instant,patches=[list(p) for p in self.patches])

    def restore(self,row):
        self.instant = row.get("instant",True)
        self.hard = row.get("hard",False)
        self.edits[int(self.hard)] = [list(p) for p in row.get("patches",[])]

    @classmethod
    def load(cls,path=FILE.with_name("test-tracks.json")):
        try:
            data = cls(**json.loads(path.read_text(encoding="utf-8")))
            if type(data.instant)!=bool or type(data.hard)!=bool or len(data.edits)!=2:
                raise ValueError
            for layout in data.edits:
                if not isinstance(layout,list) or any(not valid_patch(p) for p in layout):
                    raise ValueError
            return data
        except (OSError,TypeError,ValueError,KeyError):
            return cls()

    def save(self,path=FILE.with_name("test-tracks.json")):
        save_settings(asdict(self),path)


def setup(values,hard=False,instant=True):
    return TestSetup(CarPhysics(**{k:values[k] for k in asdict(STANDARD)}),
                     CollisionPhysics(**{k:values["wall_"+k] for k in asdict(DEFAULT_COLLISION)}),hard,instant)


class TestDrive:
    phase = "practice"
    watching = False

    def __init__(self, values, course=None):
        course = course or TestCourse()
        self.world = equipment(setup(values,course.hard))
        self.world[0].patches = course.patches
        self.player = Vehicle(*self.world)
        self.best = None

    def tick(self, controls):
        lap = self.player.move(controls)
        if lap:
            self.best = min(self.best or lap, lap)

    def close(self):
        pass


class TimeTrial(Round):
    """Both drivers start together. The temporary profile never reaches disk."""
    def __init__(self, values, level, pool, label, course=None):
        course = course or TestCourse()
        self.snapshot = course.snapshot()
        profile = Career(hard=course.hard)
        profile.edits[int(course.hard)] = self.snapshot["patches"]
        super().__init__(profile, level, pool, test_setup=setup(values,course.hard,course.instant))
        self.values = values.copy()
        self.label = label
        self.phase = "grid"

    def schedule(self):
        if self.pool and not self.error:
            seed = 42 + self.bot.car.laps
            args = (tuple(sorted(self.seen)),self.tactic) if self.reaction else ()
            self.future = self.pool.submit(search, self.setup, self.level, self.params, seed,*args)

    def launch(self):
        if self.phase == "grid":
            self.phase = "trial"
            self.schedule()

    def tick(self, controls):
        if self.phase != "trial":
            return
        lap = self.player.move(controls)
        rival = self.bot.move((self.reaction or self.driver)(None, self.bot.car))
        if lap:
            self.best = min(self.best or lap, lap)
        if rival:
            self.target = min(self.target or rival, rival)
        self.left -= 1
        if not self.left:
            self.close()
            self.phase = "results"
        elif rival:
            self.change_line()

    def summary(self):
        return dict(**self.snapshot, name=self.label, settings=self.values.copy(), rival=NAMES[self.level],
                    date=datetime.now().strftime("%Y-%m-%d %H:%M"), you=self.best, ai=self.target,
                    object_hits=[self.player.object_hits,self.bot.object_hits],
                    laps=self.player.car.laps, ai_laps=self.bot.car.laps, changes=self.changes,
                    late=self.late, error=self.error)


def gap(row):
    a,b = row["you"],row["ai"]
    if a is None or b is None:
        return "No comparison"
    if a == b:
        return "Tie"
    return f"{'You' if a<b else 'AI'} by {abs(a-b)/60:.2f} s"


class Library:
    def __init__(self, path=None):
        self.path = path or FILE.with_name("test-library.json")
        self.presets = {}
        self.history = []
        self.invalid = False
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                for name, values in data["presets"].items():
                    upgrade_settings(values)
                    setup(values)
                    self.presets[name] = values
                for row in data["history"]:
                    upgrade_settings(row["settings"])
                    setup(row["settings"])
                    if not all(k in row for k in ("name","rival","date","you","ai","laps","ai_laps")):
                        raise ValueError
                    gap(row)
                    self.history.append(row)
            except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
                self.invalid = True

    def commit(self, presets, history):
        if self.invalid:
            raise OSError("Unreadable test library")
        save_settings(dict(presets=presets, history=history), self.path)
        self.presets, self.history = presets, history

    def store(self, name, values):
        self.commit({**self.presets, name:values.copy()}, self.history)

    def remove(self, name):
        self.commit({k:v for k,v in self.presets.items() if k != name}, self.history)

    def log(self, row):
        self.commit(self.presets, [row, *self.history])

