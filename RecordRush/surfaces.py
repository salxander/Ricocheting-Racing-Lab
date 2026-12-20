"""Track modifications in world coordinates. All racers share these rules."""
import math
from dataclasses import dataclass
from pygame import Vector2
from wall_contact import nearest
import obstacles


@dataclass(frozen=True)
class Tool:
    title: str
    color: str
    description: str
    price: int
    cost: int
    radius: int
    wall: bool = False


TOOLS = {
    "boost": Tool("Boost", "#87fb67","Accelerate through the pad.",100,2,42),
    "ice": Tool("Ice", "#76deff","Lose grip while turning.",75,2,42),
    "gravel": Tool("Gravel", "#efae70","Slow down on rough ground.",60,1,42),
    "bounce": Tool("Spring wall", "#e294ff","Rebound harder on impact.",120,2,65,True),
    "sticky": Tool("Sticky wall", "#ff7187","Scrapes cost more speed.",90,2,65,True),
}
CATALOG = {**TOOLS, **obstacles.ITEMS}
BUDGET = 8
CLEAR_RADIUS = 110


def points(patches):
    return sum(TOOLS[p[0]].cost for p in patches if p[0] in TOOLS)


def contains(patch, pos):
    if patch[0] in obstacles.ITEMS:
        return obstacles.contains(patch,pos)
    k,x,y = patch
    return (pos[0]-x)**2+(pos[1]-y)**2 <= TOOLS[k].radius**2


def placement(track, key, pos, patches, *, unlimited=False, angle=0):
    if key in obstacles.ITEMS:
        return obstacles.place(track,key,pos,patches,angle,unlimited,CLEAR_RADIUS)
    tool = TOOLS[key]
    p = Vector2(pos)
    if tool.wall:
        a,b = min(((Vector2(a),Vector2(b)) for a,b in track.walls),
                  key=lambda ab:nearest(p,*ab).distance_squared_to(p))
        q = nearest(p,a,b)
        if p.distance_to(q)>40:
            return None, "Click closer to a wall."
        p = q
    else:
        if min(math.dist(p,xy) for xy in track.layout.centerline)>track.layout.road_width/2:
            return None, "Click on the road."
    patch = (key,round(p.x),round(p.y))
    if math.dist(track.starting_position, patch[1:]) < CLEAR_RADIUS+tool.radius:
        return None, "Keep the striped start area clear."
    for other in patches:
        if other[0] not in TOOLS:
            continue
        t = TOOLS[other[0]]
        if t.wall==tool.wall and math.dist(other[1:],patch[1:]) < t.radius+tool.radius:
            return None, "Move farther from the other patch."
    if not unlimited and points(patches)+tool.cost>BUDGET:
        return None, "Remove a patch to free points."
    return patch, ""


def visible(car, patch, reach):
    dx,dy = patch[1]-car.x,patch[2]-car.y
    a = math.radians(car.angle)
    return (dx*dx+dy*dy <= reach*reach and
            (dx*math.cos(a)-dy*math.sin(a)>0 or contains(patch,(car.x,car.y))))


def valid_patch(patch):
    return (isinstance(patch,(list,tuple)) and len(patch) in (3,4)
            and patch[0] in CATALOG and (len(patch)==4)==(patch[0] in obstacles.ITEMS)
            and all(type(x)==int and abs(x)<=2000 for x in patch[1:])
            and (len(patch)==3 or 0<=patch[3]<180))
