import math
import numpy as np


def subtract(a, b):
        return (a[0] - b[0], a[1] - b[1])

def cross_product(a, b):
    return (a[0] * b[1]) - (a[1] * b[0])

def segment_intersection(a, b, c, d):
    r = subtract(b, a)
    s = subtract(d, c)
    r_s = cross_product(r, s)
    c_a = subtract(c, a)
    if abs(r_s) < 1e-9:
        return None  # Lines are parallel or collinear
    t = cross_product(c_a, s) / r_s
    u = cross_product(c_a, r) / r_s

    if 0 <= t <= 1 and 0 <= u <= 1:
        intersection_x = a[0] + t * (r[0])
        intersection_y = a[1] + t * (r[1])  # or a[1] + t * (b[1] - a[1])
        return (intersection_x, intersection_y)
    else:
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
def batch_observations(
    vehicles,
    wall_array,
    sensor_angles,
    sensor_length,
    max_speed
):
    if not vehicles:
        return np.empty((0, len(sensor_angles) + 1))

    # Extract vehicle states
    x, y, angles, speeds = np.array([
        (v.x, v.y, v.angle, v.speed)
        for v in vehicles
    ], dtype=float).T

    # Calculate every sensor's absolute angle
    theta = np.radians(
        angles[:, None] + sensor_angles
    )

    # Calculate ray direction vectors
    rx = sensor_length * np.cos(theta)[:, :, None]
    ry = -sensor_length * np.sin(theta)[:, :, None]

    # Extract wall positions and directions
    cx, cy, sx, sy = wall_array

    # Calculate displacement between cars and walls
    dx = cx - x[:, None, None]
    dy = cy - y[:, None, None]

    # Cross product denominator
    denominator = rx * sy - ry * sx

    # Ignore parallel segments
    denominator[np.abs(denominator) < 1e-9] = np.nan

    # Calculate intersection parameters
    t = (dx * sy - dy * sx) / denominator
    u = (dx * ry - dy * rx) / denominator

    # Identify valid intersections
    valid = (
        (t >= 0)
        & (t <= 1)
        & (u >= 0)
        & (u <= 1)
    )

    # Invalid intersections represent maximum distance
    distances = np.where(valid, t, 1.0)

    # Find nearest wall for every sensor
    closest = distances.min(axis=2)

    # Append normalized vehicle speeds
    observations = np.column_stack(
        (closest, speeds / max_speed)
    )

    return observations
