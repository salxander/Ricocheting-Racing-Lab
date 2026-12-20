"""Obstacle geometry shared by editing, collision detection and route planning."""
from dataclasses import dataclass
import math
from pygame import Vector2
from routing import lanes
from wall_contact import closest, nearest

LIMIT = 6


@dataclass(frozen=True)
class Obstacle:
    title: str
    color: str
    description: str
    price: int
    cost: int
    radius: int
    bounce: float
    friction: float
    mass: float = 0.  # zero denotes a fixed obstacle
    arm: float = 0.


ITEMS = {
    "cone": Obstacle("Cone", "#ff963b", "Light. Knock it aside or steer around.",60,1,10,.24,.16,.12),
    "tires": Obstacle("Tire stack","#62dcfa","Heavy. A hit costs speed and can spin you.",120,2,16,.52,.45,.65),
    "barrier": Obstacle("Concrete barrier","#ffcf54","Fixed. Rotate before placing.",160,3,8,.12,.52,arm=21),
    "island": Obstacle("Traffic island","#ef709d","Fixed. Pick a side and go around.",140,2,20,.30,.34),
}


def cost(patches):
    return sum(ITEMS[p[0]].cost for p in patches if p[0] in ITEMS)


def shape(patch):
    kind,x,y,angle = patch
    spec = ITEMS[kind]
    center = Vector2(x,y)
    arm = Vector2(spec.arm,0).rotate(angle)
    return center-arm,center+arm,spec.radius


def contains(patch,pos):
    a,b,r = shape(patch)
    point = Vector2(pos)
    return (point-nearest(point,a,b)).length_squared() <= (r+3)**2


def place(track, kind, pos, patches, angle, unlimited, start_radius):
    if not unlimited and cost(patches)+ITEMS[kind].cost>LIMIT:
        return None,"Not enough obstacle points."
    patch = (kind,round(pos[0]),round(pos[1]),int(angle)%180 if kind=="barrier" else 0)
    a,b,r = shape(patch)
    if Vector2(track.starting_position).distance_to(nearest(Vector2(track.starting_position),a,b)) < start_radius+r:
        return None,"Keep the start area clear."
    if min(math.dist(pos,xy) for xy in track.layout.centerline)>track.layout.road_width/2:
        return None,"Click on the road."
    for c,d in track.walls:
        p,q = closest(a,b,Vector2(c),Vector2(d))
        if p.distance_to(q)<r+1:
            return None,"Keep the entire object inside the road."
    shapes = [(a,b,r)]
    for other in patches:
        if other[0] in ITEMS:
            c,d,s = shape(other)
            p,q = closest(a,b,c,d)
            if p.distance_to(q)<r+s+2:
                return None,"Leave space between obstacles."
            shapes.append((c,d,s))
    if lanes(track.layout.centerline,track.layout.road_width,shapes,18) is None:
        return None,"Route blocked. Leave a wider gap."
    return patch,""


class Body:
    def __init__(self,patch):
        self.patch = patch
        self.spec = ITEMS[patch[0]]
        self.velocity = Vector2()
        self.geometry = shape(patch)
        self.bounds()

    def bounds(self):
        a,b,r = self.geometry
        self.box = min(a.x,b.x)-r,max(a.x,b.x)+r,min(a.y,b.y)-r,max(a.y,b.y)+r

    def display(self):
        a = self.geometry[0]
        return (self.patch[0],a.x,a.y,0) if self.spec.mass else self.patch

    def advance(self, dt, walls, others):
        if not self.velocity.length_squared():
            return
        a,b,r = self.geometry
        n = max(1,math.ceil(self.velocity.length()*dt/(r*.5)))
        for _ in range(n):
            a += self.velocity*(dt/n)
            for c,d,(left,right,top,bottom) in walls:
                if left-r<a.x<right+r and top-r<a.y<bottom+r:
                    self.resolve(a,c,d,r)
            for body in others:
                if body is self:
                    continue
                c,d,s = body.geometry
                self.resolve(a,c,d,r+s)
        b.update(a)
        self.velocity *= math.exp(-3.8*dt)
        if self.velocity.length_squared()<4:
            self.velocity.update(0,0)
        self.bounds()

    def resolve(self,center,a,b,limit):
        delta = center-nearest(center,a,b)
        if 0 < delta.length_squared()<limit*limit:
            normal = delta.normalize()
            center += normal*(limit-delta.length())
            self.velocity -= 1.3*min(0,self.velocity.dot(normal))*normal

