import math
import numpy as np


def subtract(a, b):
    return (a[0] - b[0], a[1] - b[1])


def cross_product(a, b):
    return (a[0] * b[1]) - (a[1] * b[0])


def segment_intersection(a, b, c, d):
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-9:
        return None
    dx, dy = c[0] - a[0], c[1] - a[1]
    t = (dx * sy - dy * sx) / denominator
    if not 0 <= t <= 1:
        return None
    u = (dx * ry - dy * rx) / denominator
    if 0 <= u <= 1:
        return (a[0] + t * rx, a[1] + t * ry)
    return None


def rotate_point(point, angle):
    """Rotate a point counterclockwise by a given angle around the origin."""
    x, y = point
    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)
    x_new = x * cos_theta + y * sin_theta
    y_new = -x * sin_theta + y * cos_theta
    return (x_new, y_new)


def midpoint(a, b):
    return (
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2
    )


def ray_intersection(ax, ay, rx, ry, cx, cy, sx, sy):
    denominator = rx * sy - ry * sx

    if abs(denominator) < 1e-9:
        return None

    dx = cx - ax
    dy = cy - ay

    t = (dx * sy - dy * sx) / denominator

    if not 0 <= t <= 1:
        return None

    u = (dx * ry - dy * rx) / denominator

    if 0 <= u <= 1:
        return t

    return None


def _ray_distances(x, y, rx, ry, walls):
    """Broadcast ray/segment intersections over the last (wall) axis."""
    cx, cy, sx, sy = walls
    dx, dy = cx - x, cy - y
    denominator = rx * sy - ry * sx
    denominator[np.abs(denominator) < 1e-9] = np.nan
    t = (dx * sy - dy * sx) / denominator
    u = (dx * ry - dy * rx) / denominator
    valid = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return np.where(valid, t, 1.0).min(axis=-1)


def sensor_distances(car, walls, sensor_angles, sensor_length):
    # Keep the individual driver's original math.sin/cos rounding at wall ends.
    angles = [math.radians(car.angle + a) for a in sensor_angles]
    rx = np.array([math.cos(a) * sensor_length for a in angles])
    ry = np.array([-math.sin(a) * sensor_length for a in angles])
    return _ray_distances(car.x, car.y, rx[:, None], ry[:, None], walls)


def batch_observations(vehicles, wall_array, sensor_angles, sensor_length, max_speed):
    observations = np.empty((len(vehicles), len(sensor_angles) + 1))
    if not vehicles:
        return observations

    x, y, angles, speeds = np.array([
        (v.x, v.y, v.angle, v.speed) for v in vehicles
    ], dtype=float).T
    theta = np.radians(angles[:, None] + sensor_angles)
    rx = sensor_length * np.cos(theta)[:, :, None]
    ry = -sensor_length * np.sin(theta)[:, :, None]

    # Bound the temporary (cars, rays, walls) arrays to fit in the CPU cache.
    for start in range(0, len(vehicles), 32):
        block = slice(start, start + 32)
        observations[block, :-1] = _ray_distances(
            x[block, None, None], y[block, None, None], rx[block], ry[block], wall_array
        )
    observations[:, -1] = speeds / max_speed
    return observations
