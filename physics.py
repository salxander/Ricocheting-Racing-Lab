"""Per-attempt car settings. The saved policies use their training speed scale."""
from dataclasses import asdict, dataclass, replace
import json
import math

import configs as cfg


@dataclass(frozen=True)
class CarPhysics:
    max_speed: float = cfg.MAX_SPEED
    acceleration: float = cfg.ACCELERATION
    brake_power: float = cfg.BRAKE_POWER
    friction: float = cfg.FRICTION
    wheelbase: float = cfg.WHEELBASE
    steering: float = cfg.MAX_STEERING_ANGLE
    grip: float = cfg.MAX_LATERAL_ACCELERATION
    length: int = cfg.CAR_WIDTH
    width: int = cfg.CAR_HEIGHT

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {key}")
            if not 0 < value <= 10000 and not (key == "friction" and value == 0):
                raise ValueError(f"Invalid {key}")
        if self.steering >= 90 or self.max_speed > 1200:
            raise ValueError("Steering must be below 90 degrees and speed at most 1200 px/s")
        if any(type(v) is not int or not 5 <= v <= 120 for v in (self.length, self.width)):
            raise ValueError("Use whole car dimensions from 5 to 120 px")

    def turning_radius(self, speed):
        return max(self.wheelbase / math.tan(math.radians(self.steering)),
                   speed ** 2 / self.grip)

    def metadata(self):
        return json.dumps(asdict(self), sort_keys=True)


STANDARD = CarPhysics()
AGILE = replace(STANDARD, steering=25, grip=1600)
# Pre-metadata NPZ files were trained using these specific settings.
LEGACY = CarPhysics(600, 300, 500, 75, 30, 15, 1300, 40, 20)
