"""World-space circuit variants and a geometric reference driver."""
from dataclasses import asdict, dataclass
import json
from functools import lru_cache
import math
from types import SimpleNamespace

import numpy as np

from configs import FIXED_DT, MAX_STEPS
from physics import STANDARD, CarPhysics
from tracks.circuits import NEW_TRACKS
from tracks import figure_eight, oval

SCALES = dict(orlando_speedway=1.6, lime_rock=2.0, laguna_seca=2.6,
              road_atlanta=2.4, road_america=2.5, watkins_glen=2.9)
TRACKS = {"figure_eight": figure_eight, "oval": oval, **NEW_TRACKS}


@dataclass(frozen=True)
class TrackSettings:
    key: str
    scale: float = 1.0
    road_width: float | None = None

    def __post_init__(self):
        if self.key not in TRACKS or type(self.scale) not in (int, float) or not 0.5 <= self.scale <= 5:
            raise ValueError("Choose a valid circuit and a scale between 0.5 and 5")
        if self.road_width is not None:
            if self.key not in NEW_TRACKS or type(self.road_width) not in (int, float) or not 40 <= self.road_width <= 300:
                raise ValueError("Custom widths from 40 to 300 px require a spline circuit")

    @classmethod
    def enlarged(cls, key):
        return cls(key, SCALES[key], 140)

    @property
    def width(self):
        return self.road_width or getattr(TRACKS[self.key], "road_width", None)


def validate_walls(layout):
    """Detect intersections between non-neighboring wall segments or gates."""
    polygons = [layout.OUTER_VERTICES, *layout.INNER_POLYGONS]
    walls = [(a, b) for poly in polygons for a, b in zip(poly, poly[1:] + poly[:1])]
    lines = np.asarray(walls + layout.CHECKPOINTS)
    a, b = lines[:, 0], lines[:, 1]
    i, j = np.triu_indices(len(lines), 1)
    # Neighboring walls and incident gates share precisely one endpoint.
    distinct = np.ones(len(i), dtype=bool)
    for p in (a, b):
        for q in (a, b):
            distinct &= (p[i] != q[j]).any(axis=1)
    i, j = i[distinct], j[distinct]

    def side(m, n):
        u, v = b[m] - a[m], n - a[m]
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    overlap = (np.maximum(np.minimum(a[i], b[i]), np.minimum(a[j], b[j]))
               <= np.minimum(np.maximum(a[i], b[i]), np.maximum(a[j], b[j]))).all(axis=1)
    if (overlap & (side(i, a[j]) * side(i, b[j]) <= 0)
            & (side(j, a[i]) * side(j, b[i]) <= 0)).any():
        raise ValueError("Intersecting walls or gates. Increase scale or reduce road width.")


@lru_cache(maxsize=32)
def build_layout(settings):
    base = TRACKS[settings.key]
    scale = settings.scale
    if scale == 1 and settings.width == getattr(base, "road_width", None):
        return base

    def scaled(points):
        return [(x * scale, y * scale) for x, y in points]

    if settings.key not in NEW_TRACKS:
        return SimpleNamespace(__name__=settings.key, STARTING_ANGLE=base.STARTING_ANGLE,
                               OUTER_VERTICES=scaled(base.OUTER_VERTICES),
                               INNER_POLYGONS=[scaled(poly) for poly in base.INNER_POLYGONS],
                               CHECKPOINTS=[tuple(scaled(gate)) for gate in base.CHECKPOINTS])

    # Both polygons were sampled at matching positions. Move their midpoints
    # and their perpendicular offsets independently, including gate endpoints.
    def resize(a, b):
        midpoint = (np.array(a) + b) * (scale / 2)
        offset = (np.array(a) - b) * (settings.width / (2 * base.road_width))
        return tuple((midpoint + offset).tolist()), tuple((midpoint - offset).tolist())

    outer, inner = zip(*(resize(a, b) for a, b in zip(base.OUTER_VERTICES, base.INNER_POLYGONS[0])))
    layout = SimpleNamespace(__name__=base.__name__, title=base.title,
                             OUTER_VERTICES=outer, INNER_POLYGONS=(inner,),
                             CHECKPOINTS=[resize(*gate) for gate in base.CHECKPOINTS],
                             STARTING_ANGLE=base.STARTING_ANGLE, road_width=settings.width,
                             centerline=base.centerline * scale)
    validate_walls(layout)
    return layout


class ReferenceDriver:
    """Pure pursuit with a speed profile limited by curvature and braking distance."""

    def __init__(self, layout, physics=STANDARD):
        self.physics = physics
        path = np.vstack((layout.centerline, layout.centerline[0]))
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        count = round(distance[-1] / 5)
        self.spacing = distance[-1] / count
        self.path = np.column_stack([np.interp(np.arange(count) * self.spacing, distance, x)
                                     for x in path.T])
        # Circumcircle curvature through three points, about 40 px apart.
        u = np.roll(self.path, 8, axis=0) - self.path
        v = np.roll(self.path, -8, axis=0) - self.path
        lengths = [np.linalg.norm(edge, axis=1) for edge in (u, v, u - v)]
        curvature = 2 * np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) / np.prod(lengths, axis=0)
        limits = np.minimum((0.93 * physics.max_speed)**2,
                            0.70 * physics.grip / np.maximum(curvature, 1e-8))
        # Propagate the braking bound backwards, including across the finish.
        for _ in range(2):
            for i in reversed(range(count)):
                limits[i] = min(limits[i], limits[(i+1) % count]
                                + 2 * 0.75 * physics.brake_power * self.spacing)
        self.speeds = np.sqrt(limits)
        self.estimated_lap = float(np.sum(self.spacing / self.speeds))

    def action(self, car):
        offset = self.path - (car.x, car.y)
        closest = int(np.argmin(np.einsum("ij,ij->i", offset, offset)))
        ahead = round(max(45, car.speed * 0.20) / self.spacing)
        dx, dy = offset[(closest + ahead) % len(offset)]
        angle = math.radians(car.angle)
        lateral = -dx * math.sin(angle) - dy * math.cos(angle)
        turn = math.atan2(2 * self.physics.wheelbase * lateral, dx*dx + dy*dy)
        steering = math.degrees(turn) / self.physics.steering
        throttle = (self.speeds[(closest + 3) % len(offset)] - car.speed) / 20
        return float(max(-1, min(1, throttle))), max(-1, min(1, steering))


@dataclass(frozen=True)
class Setup:
    track: TrackSettings
    car: CarPhysics = STANDARD

    def save(self, path):
        pending = path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        pending.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            result = cls(TrackSettings(**data["track"]), CarPhysics(**data["car"]))
            build_layout(result.track)
            return result
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid track or car settings") from exc


@lru_cache(maxsize=32)
def time_limit(settings):
    layout = build_layout(settings)
    if layout is TRACKS[settings.key]:
        return MAX_STEPS
    if not hasattr(layout, "centerline"):
        return max(MAX_STEPS, math.ceil(MAX_STEPS * settings.scale))
    # Use a common budget for every driver on a given circuit.
    return max(MAX_STEPS, math.ceil(3 * ReferenceDriver(layout).estimated_lap / FIXED_DT))
