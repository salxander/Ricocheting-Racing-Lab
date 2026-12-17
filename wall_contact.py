"""Capsule collision geometry and inelastic solo wall response."""
import math
from dataclasses import dataclass
from pygame import Vector2


@dataclass(frozen=True)
class CollisionPhysics:
    restitution: float = .25
    friction: float = .32
    slip_decay: float = 7.
    spin_decay: float = 9.

    def __post_init__(self):
        if not (0 <= self.restitution <= 1 and 0 <= self.friction <= 2
                and 0 <= self.slip_decay <= 60 and 0 <= self.spin_decay <= 60):
            raise ValueError("Use bounce 0–1, wall friction 0–2, and damping 0–60.")


DEFAULT_COLLISION = CollisionPhysics()


def spine(position, forward, length, width):
    radius = min(length, width)/2
    axis = forward if length >= width else Vector2(-forward.y, forward.x)
    arm = axis * (abs(length-width)/2)
    return position-arm, position+arm, radius


def nearest(p, a, b):
    d = b-a
    size = d.length_squared()
    return a if not size else a+d*max(0., min(1., (p-a).dot(d)/size))


def closest(a, b, c, d):
    """Closest points on two finite segments, including a shared endpoint."""
    u, v = b-a, d-c
    det = u.cross(v)
    if det:
        s, t = (c-a).cross(v)/det, (c-a).cross(u)/det
        if 0 <= s <= 1 and 0 <= t <= 1:
            point = a+u*s
            return point, point
    return min(((a, nearest(a,c,d)), (b, nearest(b,c,d)),
                (nearest(c,a,b), c), (nearest(d,a,b), d)),
               key=lambda pair: pair[0].distance_squared_to(pair[1]))


def touch(body, wall):
    a, b, radius = body
    p, q = closest(a, b, *wall)
    return (p,q) if p.distance_squared_to(q) <= radius**2 else None


def body_of(car):
    return spine(Vector2(car.x,car.y), Vector2(1,0).rotate(-car.angle),
                 car.physics.length, car.physics.width)


class WallContact:
    def __init__(self, track, physics=DEFAULT_COLLISION):
        self.physics = physics
        self.segments = [(Vector2(a), Vector2(b), bounds)
                         for (a,b), bounds in zip(track.walls, track.wall_bounds) if a != b]
        self.slip = Vector2()
        self.spin = 0.0
        self.clear_ticks = 3

    def step(self, car, throttle, steering, dt):
        start = Vector2(car.x, car.y)
        self.path = [(car.x, car.y)]
        heading = car.angle
        p = car.physics
        car.update(throttle, steering, dt)
        damped = self.slip * math.exp(-self.physics.slip_decay * dt)
        spin = self.spin * math.exp(-self.physics.spin_decay * dt)
        target = Vector2(car.x,car.y) + damped*dt
        rotation = car.angle - heading - math.degrees(spin*dt)
        velocity = Vector2(1,0).rotate(-car.angle)*car.speed+damped
        remaining = dt
        report = None
        for iteration in range(6):
            motion = target-start
            margin = car.radius
            left, right = min(start.x,target.x)-margin, max(start.x,target.x)+margin
            top, bottom = min(start.y,target.y)-margin, max(start.y,target.y)+margin
            candidates = [(a,b) for a,b,(x1,x2,y1,y2) in self.segments
                          if right >= x1 and left <= x2 and bottom >= y1 and top <= y2]

            def contact(t):
                forward = Vector2(1,0).rotate(-(heading+rotation*t))
                body = spine(start+motion*t, forward, p.length, p.width)
                for wall in candidates:
                    pair = touch(body,wall)
                    if pair:
                        return pair
                return None

            travel = motion.length()+margin*abs(math.radians(rotation))
            checks = max(1, math.ceil(travel/1.5))
            for index in range(1,checks+1) if candidates else ():
                hi = index/checks
                pair = contact(hi)
                if pair:
                    break
            else:
                car.x, car.y = target
                car.angle = heading+rotation if report else car.angle-math.degrees(spin*dt)
                if report is None:
                    self.slip, self.spin = damped, spin
                    self.clear_ticks += 1
                    return None
                break

            lo = (index-1)/checks
            for _ in range(14):
                mid = (lo+hi)/2
                hit = contact(mid)
                if hit:
                    hi, pair = mid, hit
                else:
                    lo = mid
            start += motion*lo
            heading += rotation*lo
            car.x, car.y, car.angle = start.x, start.y, heading
            self.path.append((car.x, car.y))
            normal = (pair[0]-pair[1]).normalize()
            arm = pair[1]-start
            inertia = (p.length**2+p.width**2)/12
            before = velocity.length_squared()+inertia*spin**2
            impact = max(0., -velocity.dot(normal)-arm.cross(normal)*spin)
            impulse = (1+self.physics.restitution)*impact/(1+arm.cross(normal)**2/inertia)
            velocity += normal*impulse
            spin += arm.cross(normal)*impulse/inertia
            tangent = Vector2(-normal.y,normal.x)
            drag = -(velocity.dot(tangent)+arm.cross(tangent)*spin)/(1+arm.cross(tangent)**2/inertia)
            max_drag = self.physics.friction * impulse
            drag = min(max_drag, max(-max_drag, drag))
            velocity += tangent*drag
            spin += arm.cross(tangent)*drag/inertia
            # At a second constraint remove inward drift and suppress wedging yaw.
            if iteration:
                spin = 0.
                velocity -= normal*min(0.,velocity.dot(normal))
            if report is None:
                report = dict(impact_speed=0.,energy_lost=0.,new_contact=self.clear_ticks>=3)
                self.clear_ticks = 0
            report["impact_speed"] = max(report["impact_speed"],impact)
            report["energy_lost"] += max(0.,(before-velocity.length_squared()-inertia*spin**2)/2)
            remaining *= 1-lo
            target = start+velocity*remaining
            rotation = -math.degrees(spin*remaining)
        else:
            report["energy_lost"] += (velocity.length_squared()+inertia*spin**2)/2
            velocity,spin = Vector2(),0.
        forward = Vector2(1,0).rotate(-car.angle)
        car.speed = min(p.max_speed,max(0.,velocity.dot(forward)))
        self.slip, self.spin = velocity-forward*car.speed, spin
        self.path.append((car.x, car.y))
        return report
