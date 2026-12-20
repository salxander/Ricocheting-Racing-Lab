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
    slow_turn_reduction: float = 0
    slow_turn_limit: float = 0
    steering_response: float = 0
    full_steering_speed: float = 300
    reverse_speed: float = 0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {key}")
            if key == "reverse_speed":
                if not 0 <= value <= 250:
                    raise ValueError("Reverse speed must be between 0 and 250 px/s")
            elif key == "slow_turn_reduction":
                if not 0 <= value <= 95:
                    raise ValueError("Low-speed turn reduction must be between 0 and 95 percent")
            elif key in ("slow_turn_limit", "steering_response", "full_steering_speed"):
                lo, hi = {"slow_turn_limit": (0, 720), "steering_response": (0, .6),
                          "full_steering_speed": (150, 1000)}[key]
                if not lo <= value <= hi:
                    raise ValueError(f"Invalid {key}")
            elif not 0 < value <= 10000 and not (key == "friction" and value == 0):
                raise ValueError(f"Invalid {key}")
        if self.steering >= 90 or self.max_speed > 1200:
            raise ValueError("Steering must be below 90 degrees and speed at most 1200 px/s")
        if any(type(v) is not int or not 5 <= v <= 120 for v in (self.length, self.width)):
            raise ValueError("Use whole car dimensions from 5 to 120 px")

    def steering_factor(self, speed):
        # Smoothstep keeps the steering response continuous at both thresholds.
        end = min(self.full_steering_speed, self.max_speed)
        if not self.slow_turn_reduction or speed >= end:
            return 1.0
        start = min(100, end / 2)
        t = max(0, (speed - start) / (end - start))
        return 1 - self.slow_turn_reduction / 100 * (1 - t*t*(3 - 2*t))

    def steering_rate(self, speed, rate):
        """Apply the speed curve and optional cap to steering, never wall spin."""
        rate *= self.steering_factor(speed)
        end = min(self.full_steering_speed, self.max_speed)
        if not self.slow_turn_limit or speed >= end:
            return rate
        limit = math.radians(self.slow_turn_limit)
        if abs(rate) <= limit:
            return rate
        # Ease out of the cap over the last quarter to avoid a sudden jump.
        t = max(0, 4*speed/end - 3)
        return math.copysign(limit + (abs(rate)-limit)*t*t*(3-2*t), rate)

    def turning_radius(self, speed):
        radius = max(self.wheelbase / math.tan(math.radians(self.steering)),
                     speed ** 2 / self.grip)
        if speed <= 0:
            return radius / self.steering_factor(0)
        return speed / self.steering_rate(speed, speed / radius)

    def metadata(self):
        return json.dumps(asdict(self), sort_keys=True)


STANDARD = CarPhysics()
AGILE = replace(STANDARD, steering=25, grip=1600)
# Pre-metadata NPZ files were trained using these specific settings.
LEGACY = CarPhysics(600, 300, 500, 75, 30, 15, 1300, 40, 20)
