"""Project simulation coordinates without changing world geometry."""
from dataclasses import dataclass
import pygame


@dataclass(frozen=True)
class Camera:
    center: tuple
    size: tuple
    zoom: float

    @classmethod
    def for_track(cls, track, size, follow=None):
        if follow is not None:
            return cls((follow.x, follow.y), size, min(size[0]/870, size[1]/610))
        xs, ys = zip(*track.outer_vertices)
        width, height = max(xs)-min(xs), max(ys)-min(ys)
        zoom = min((size[0]-56)/width, (size[1]-56)/height)
        return cls(((min(xs)+max(xs))/2, (min(ys)+max(ys))/2), size, zoom)

    def point(self, position):
        return (round(self.size[0]/2 + (position[0] - self.center[0])*self.zoom),
                round(self.size[1]/2 + (position[1] - self.center[1])*self.zoom))

    def draw(self, surface, track, car, trail):
        surface.fill("#132e29")
        for polygon in [track.outer_vertices, *track.inner_polygons]:
            points = list(map(self.point, polygon))
            fill = "#384348" if polygon is track.outer_vertices else "#132e29"
            pygame.draw.polygon(surface, fill, points)
            pygame.draw.lines(surface, "#a3b4ad", True, points, 2)
        for i, (a, b) in enumerate(track.checkpoints):
            active = i == car.next_checkpoint
            color = "#ffcc74" if active else "#f7f7f7" if i == len(track.checkpoints)-1 else "#627074"
            pygame.draw.line(surface, color, self.point(a), self.point(b), 3 if active else 1)
        if len(trail) >= 2:
            pygame.draw.lines(surface, "#53d7aa", False, list(map(self.point, trail)), 2)
        from wall_contact import body_of
        a, b, radius = body_of(car)
        color = "#69fbbe" if car.alive else "#ff7468"
        r = max(1, round(radius*self.zoom))
        pygame.draw.line(surface,color,self.point(a),self.point(b),2*r)
        for point in (a,b):
            pygame.draw.circle(surface,color,self.point(point),r)
        pygame.draw.circle(surface,"#ffffff",self.point(a),max(1,r//3))
        if self.zoom < 0.6:
            pygame.draw.circle(surface, "#f2fff9", self.point((car.x, car.y)), 9, 1)
