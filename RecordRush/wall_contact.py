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


def solid_contact(body, obstacle):
    """Return the two surface contact points for a rounded solid."""
    a,b,radius = body
    start,end,thickness = obstacle
    p,q = closest(a,b,start,end)
    delta = p-q
    if delta.length_squared() > (radius+thickness)**2:
        return None
    if not delta.length_squared():
        # Only possible if initialized inside a solid.
        delta = Vector2(1,0)
        return p,p-delta
    return p,q+delta.normalize()*thickness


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
        from obstacles import ITEMS, Body
        self.patches = getattr(track,"patches",())
        self.solids = [Body(p) for p in self.patches if p[0] in ITEMS]

    def reset_objects(self):
        from obstacles import Body
        self.solids = [Body(body.patch) if body.spec.mass else body for body in self.solids]

    def step(self, car, throttle, steering, dt):
        for obj in self.solids:
            obj.advance(dt,self.segments,self.solids)
        start = Vector2(car.x, car.y)
        self.path = [(car.x, car.y)]
        heading = car.angle
        p = car.physics
        surface = None
        if self.patches:
            from surfaces import contains
            surface = next((p[0] for p in self.patches if p[0] in ("ice","gravel","boost") and contains(p,start)),None)
        car.update(throttle, steering, dt, surface)
        damped = self.slip * math.exp(-self.physics.slip_decay * dt)
        spin = self.spin * math.exp(-self.physics.spin_decay * dt)
        target = Vector2(car.x,car.y) + damped*dt
        rotation = car.angle - heading - math.degrees(spin*dt)
        velocity = Vector2(1,0).rotate(-car.angle)*car.speed+damped
        remaining = dt
        report = None
        pushed = set()
        for iteration in range(6):
            motion = target-start
            margin = car.radius
            left, right = min(start.x,target.x)-margin, max(start.x,target.x)+margin
            top, bottom = min(start.y,target.y)-margin, max(start.y,target.y)+margin
            candidates = [(a,b) for a,b,(x1,x2,y1,y2) in self.segments
                          if right >= x1 and left <= x2 and bottom >= y1 and top <= y2]

            nearby = []
            for obj in self.solids:
                x1,x2,y1,y2 = obj.box
                if right >= x1 and left <= x2 and bottom >= y1 and top <= y2 and obj not in pushed:
                    nearby.append(obj)

            def contact(t):
                forward = Vector2(1,0).rotate(-(heading+rotation*t))
                body = spine(start+motion*t, forward, p.length, p.width)
                for wall in candidates:
                    pair = touch(body,wall)
                    if pair:
                        return pair,None
                for obj in nearby:
                    pair = solid_contact(body,obj.geometry)
                    if pair:
                        return pair,obj
                return None

            travel = motion.length()+margin*abs(math.radians(rotation))
            checks = max(1, math.ceil(travel/1.5))
            for index in range(1,checks+1) if candidates or nearby else ():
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
            pair,obj = pair
            normal = (pair[0]-pair[1]).normalize()
            arm = pair[1]-start
            inertia = (p.length**2+p.width**2)/12
            before = velocity.length_squared()+inertia*spin**2
            relative = velocity if obj is None else velocity-obj.velocity
            impact = max(0., -relative.dot(normal)-arm.cross(normal)*spin)
            bounce, friction = self.physics.restitution, self.physics.friction
            for patch in self.patches:
                if patch[0] in ("bounce","sticky") and contains(patch,pair[1]):
                    bounce,friction = (.98,.02) if patch[0]=="bounce" else (.02,1.4)
                    break
            inverse_mass = 0.
            if obj is not None:
                bounce,friction = obj.spec.bounce,obj.spec.friction
                if obj.spec.mass:
                    inverse_mass = 1/obj.spec.mass
            impulse = (1+bounce)*impact/(1+inverse_mass+arm.cross(normal)**2/inertia)
            velocity += normal*impulse
            spin += arm.cross(normal)*impulse/inertia
            tangent = Vector2(-normal.y,normal.x)
            drag = -(relative.dot(tangent)+arm.cross(tangent)*spin)/(1+inverse_mass+arm.cross(tangent)**2/inertia)
            max_drag = friction * impulse
            drag = min(max_drag, max(-max_drag, drag))
            velocity += tangent*drag
            spin += arm.cross(tangent)*drag/inertia
            if inverse_mass:
                obj.velocity -= (normal*impulse+tangent*drag)*inverse_mass
                obj.advance(remaining*(1-lo),self.segments,self.solids)
                pushed.add(obj)
            # At a second constraint remove inward drift and suppress wedging yaw.
            if iteration and not inverse_mass:
                spin = 0.
                velocity -= normal*min(0.,velocity.dot(normal))
            if report is None:
                report = dict(impact_speed=0.,energy_lost=0.,new_contact=self.clear_ticks>=3)
                self.clear_ticks = 0
            if obj is not None:
                report["obstacle"] = obj.patch[0]
            report["impact_speed"] = max(report["impact_speed"],impact)
            report["energy_lost"] += max(0.,(before-velocity.length_squared()-inertia*spin**2)/2)
            remaining *= 1-lo
            target = start+velocity*remaining
            rotation = -math.degrees(spin*remaining)
        else:
            report["energy_lost"] += (velocity.length_squared()+inertia*spin**2)/2
            velocity,spin = Vector2(),0.
        forward = Vector2(1,0).rotate(-car.angle)
        # Keep backward drive signed, but leave a forward impact's rebound in slip.
        lower = -p.reverse_speed if car.speed < 0 else 0.
        car.speed = min(p.max_speed,max(lower,velocity.dot(forward)))
        self.slip, self.spin = velocity-forward*car.speed, spin
        self.path.append((car.x, car.y))
        return report
