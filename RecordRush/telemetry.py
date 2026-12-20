"""One trace per valid lap, measured only from the live simulation."""
from dataclasses import dataclass, field
from math import dist

@dataclass
class Trace:
    points: list = field(default_factory=list)
    brakes: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    splits: list = field(default_factory=list)
    obstacle_hits: int = 0
    distance: float = 0.
    braking: bool = False

    def sample(self, car, ticks, throttle, hit, crossed):
        point = (round(car.x,1),round(car.y,1))
        self.distance += dist(car.previous_position,(car.x,car.y))
        if len(self.points) < 2400 and (ticks%3 == 1 or crossed):
            self.points.append(point)
        if throttle < -.1 and not self.braking and len(self.brakes)<150:
            self.brakes.append(point)
        self.braking = throttle < -.1
        if hit and hit["new_contact"] and len(self.hits)<150:
            self.hits.append(point)
            self.obstacle_hits += int("obstacle" in hit)
        if crossed:
            self.splits.append(ticks)

    def result(self):
        return dict(points=self.points,brakes=self.brakes,hits=self.hits,obstacle_hits=self.obstacle_hits,
                    speed=round(60*self.distance/self.splits[-1]),
                    sectors=[b-a for a,b in zip([0]+self.splits,self.splits)])


def compare(player, rival):
    if not player or not rival:
        return []
    return [(i+1,(a-b)/60) for i,(a,b) in
            enumerate(zip(player["sectors"],rival["sectors"]))]

