"""Recoverable solo wall contact for the experimental driving mode."""
import math

from pygame import Vector2


def overlaps(segment, position, forward, half_length, half_width):
    """Test a segment against an oriented rectangular car using separating axes."""
    side = Vector2(-forward.y, forward.x)
    midpoint, extent = segment
    offset = midpoint - position
    if abs(offset.dot(forward)) > half_length + abs(extent.dot(forward)):
        return False
    if abs(offset.dot(side)) > half_width + abs(extent.dot(side)):
        return False
    normal = Vector2(-extent.y, extent.x)
    return abs(offset.dot(normal)) <= (half_length * abs(forward.dot(normal))
                                       + half_width * abs(side.dot(normal)))


class WallContact:
    restitution = 0.25
    friction = 0.32

    def __init__(self, track):
        self.segments = [(Vector2(a).lerp(b, .5), (Vector2(b) - Vector2(a)) * .5)
                         for a, b in track.walls if a != b]
        self.bounds = [tuple(b) for (a, c), b in zip(track.walls, track.wall_bounds) if a != c]
        self.slip = Vector2()
        self.spin = 0.0

    def step(self, car, throttle, steering, dt):
        start = Vector2(car.x, car.y)
        initial_heading = car.angle
        p = car.physics
        car.update(throttle, steering, dt)
        drive_angle = car.angle
        forward = Vector2(1, 0).rotate(-drive_angle)
        damped_slip = self.slip * math.exp(-7 * dt)
        spin = self.spin * math.exp(-9 * dt)
        target = Vector2(car.x, car.y) + damped_slip * dt
        target_heading = drive_angle - math.degrees(spin * dt)
        motion = target - start
        margin = car.radius
        left, right = min(start.x, target.x)-margin, max(start.x, target.x)+margin
        top, bottom = min(start.y, target.y)-margin, max(start.y, target.y)+margin
        candidates = [s for s, (x1, x2, y1, y2) in zip(self.segments, self.bounds)
                      if right >= x1 and left <= x2 and bottom >= y1 and top <= y2]

        def contact(t):
            position = start + motion * t
            direction = Vector2(1, 0).rotate(-(initial_heading + (target_heading-initial_heading)*t))
            return next((wall for wall in candidates
                         if overlaps(wall, position, direction, p.length/2, p.width/2)), None)

        # Bound the movement of the furthest corner between overlap checks.
        travel = motion.length() + margin * abs(math.radians(target_heading-initial_heading))
        checks = max(1, math.ceil(travel / 1.5))
        for index in range(1, checks+1) if candidates else ():
            hi = index/checks
            wall = contact(hi)
            if wall is None:
                continue
            lo = (index-1)/checks
            for _ in range(12):
                mid = (lo+hi)/2
                hit = contact(mid)
                if hit is None:
                    lo = mid
                else:
                    hi, wall = mid, hit
            position = start + motion * lo
            heading = initial_heading + (target_heading-initial_heading)*lo
            car.x, car.y, car.angle = position.x, position.y, heading
            return self.resolve(car, wall, forward*car.speed+damped_slip, spin)
        car.x, car.y = target
        car.angle = target_heading
        self.slip, self.spin = damped_slip, spin
        return None

    def resolve(self, car, wall, velocity, spin):
        pos = Vector2(car.x, car.y)
        midpoint, extent = wall
        tangent = extent.normalize()
        normal = Vector2(-tangent.y, tangent.x)
        if (pos-midpoint).dot(normal) < 0:
            normal = -normal
        corners = [Vector2(p) for p in car.get_corners()]
        depths = [(point-midpoint).dot(normal) for point in corners]
        support = [point for point, depth in zip(corners, depths) if depth < min(depths)+.05]
        point = sum(support, Vector2()) / len(support)
        length = extent.length()
        contact = midpoint + tangent * max(-length, min(length, tangent.dot(point-midpoint)))
        arm = contact-pos
        inertia = (car.physics.length**2+car.physics.width**2)/12

        def point_velocity():
            return velocity + Vector2(-arm.y, arm.x)*spin

        def apply(axis, amount):
            nonlocal velocity, spin
            velocity = velocity + axis*amount
            spin += arm.cross(axis)*amount/inertia

        initial_energy = (velocity.length_squared() + inertia*spin**2)/2
        impact = max(0.0, -point_velocity().dot(normal))
        impulse = (1+self.restitution)*impact/(1+arm.cross(normal)**2/inertia)
        apply(normal, impulse)
        tangential = -point_velocity().dot(tangent)/(1+arm.cross(tangent)**2/inertia)
        apply(tangent, max(-self.friction*impulse, min(self.friction*impulse, tangential)))
        # Resolve the rest of the tick from the last non-overlapping pose.
        # The impulse is dissipative and no residual translation is added.
        energy = (velocity.length_squared() + inertia*spin**2)/2
        forward = Vector2(1, 0).rotate(-car.angle)
        car.speed = min(car.physics.max_speed, max(0.0, velocity.dot(forward)))
        self.slip = velocity - forward*car.speed
        self.spin = spin
        return {"impact_speed": impact, "energy_lost": max(0.0, initial_energy-energy)}
