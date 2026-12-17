"""Simulator-scale interpretations of six silhouettes from the reference sheet."""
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


NEW_TRACKS = {
    layout.__name__: layout for layout in (
        circuit("orlando_speedway", "Orlando Speedway", [
            (540, 555), (270, 540), (155, 430), (110, 245), (160, 145),
            (340, 130), (565, 205), (790, 345), (880, 455), (800, 545),
        ], 118),
        circuit("lime_rock", "Lime Rock Park", [
            (500, 545), (230, 545), (110, 485), (150, 395), (270, 385),
            (300, 285), (455, 185), (605, 140), (735, 195), (870, 335),
            (810, 495), (710, 545),
        ], 94),
        circuit("laguna_seca", "Laguna Seca", [
            (550, 175), (740, 170), (850, 220), (880, 350), (790, 408),
            (630, 370), (526, 390), (479, 461), (525, 505), (660, 491),
            (741, 528), (722, 599), (639, 629), (490, 607), (360, 551), (200, 461),
            (175, 365), (320, 307), (315, 215),
            (405, 175),
        ], 60),
        circuit("road_atlanta", "Road Atlanta", [
            (600, 355), (785, 263), (886, 175), (824, 107), (690, 162),
            (607, 191), (543, 217), (477, 222), (398, 259), (302, 270),
            (155, 309), (130, 471), (188, 574), (315, 571), (367, 473),
        ], 76),
        circuit("road_america", "Road America", [
            (490, 566), (244, 566), (128, 509), (113, 376), (190, 321),
            (374, 345), (569, 429), (693, 445), (727, 365), (662, 303),
            (548, 252), (458, 211), (314, 222), (233, 172), (283, 101),
            (454, 107), (665, 160), (849, 235), (866, 318), (811, 430),
            (811, 518), (761, 574),
        ], 67, 16),
        circuit("watkins_glen", "Watkins Glen", [
            (536, 166), (706, 164), (825, 183), (839, 277), (751, 351),
            (761, 421), (888, 444), (900, 514), (793, 548), (681, 549),
            (592, 517), (638, 418), (611, 362), (486, 407), (444, 524),
            (315, 561), (163, 541), (119, 488), (146, 358), (245, 315),
            (334, 227), (427, 176),
        ], 68, 14),
    )
}
