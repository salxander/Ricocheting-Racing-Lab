import math
from types import SimpleNamespace

import numpy as np


def circuit(key, title, points, width, gates=12):
    """Sample a closed Catmull–Rom spline and offset it along its normals."""
    control = np.asarray(points, dtype=float)
    t = np.arange(12)[:, None] / 12
    samples = []
    for i, p in enumerate(control):
        prev, end, after = control[[(i - 1) % len(control), (i + 1) % len(control),
                                    (i + 2) % len(control)]]
        samples.extend(0.5 * (2 * p + (end - prev) * t
                       + (2 * prev - 5 * p + 4 * end - after) * t**2
                       + (3 * p - prev - 3 * end + after) * t**3))
    curve = np.asarray([*samples, samples[0]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    # A 6 px sample spacing keeps wall segments short even on the fast corners.
    count = math.ceil(length[-1] / (gates * 6)) * gates
    distances = np.linspace(0, length[-1], count, endpoint=False)
    center = np.column_stack([np.interp(distances, length, axis) for axis in curve.T])
    # Round tight changes of direction before offsetting the walls. This
    # keeps the inner edge from folding back through hairpin approaches.
    for _ in range(3):
        center = sum(np.roll(center, shift, axis=0) for shift in range(-6, 7)) / 13
    tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
    normals = tangent[:, [1, 0]] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    left = center + (width / 2) * normals
    right = center - (width / 2) * normals
    # Keep just enough wall vertices to follow the turns. Gate endpoints use
    # these same vertices so a car cannot pass a gate between it and the wall.
    gate_indices = list(range(count // gates, count, count // gates)) + [0]
    wall_indices = sorted(set(range(0, count, 4)) | set(gate_indices))
    walls = [tuple(map(tuple, wall[wall_indices].tolist())) for wall in (left, right)]
    checkpoints = [(tuple(left[i].tolist()), tuple(right[i].tolist())) for i in gate_indices]

    def area(polygon):
        return abs(sum(x1*y2 - y1*x2 for (x1, y1), (x2, y2) in
                       zip(polygon, polygon[1:] + polygon[:1])))

    outer, inner = sorted(walls, key=area, reverse=True)
    return SimpleNamespace(__name__=key, title=title, OUTER_VERTICES=outer,
                           centerline=center, road_width=width,
                           INNER_POLYGONS=(inner,), CHECKPOINTS=checkpoints,
                           STARTING_ANGLE=math.degrees(math.atan2(-tangent[0, 1], tangent[0, 0])))

from physics import STANDARD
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

def course(hard=False):
    seed = 923
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2*math.pi, 18, endpoint=False)
    phases = rng.uniform(0, 2*math.pi, 3)
    amplitudes = rng.uniform([.05, .03, .015], [.16, .12, .07])
    radius = 1 + sum(a*np.cos(n*angles+p)
                     for n, (a, p) in enumerate(zip(amplitudes, phases), start=2))
    x_scale = rng.uniform(660, 880)
    y_scale = rng.uniform(510, 710)
    points = np.column_stack((x_scale * radius * np.cos(angles),
                              y_scale * radius * np.sin(angles)))
    if rng.integers(2):
        points = points[::-1]
    if hard:
        points[8] *= .86
    layout = circuit("923", "The Pinch" if hard else "Classic", points, 116 if hard else 140, 14)
    layout.max_steps = 2400
    return layout


