import math

import numpy as np
import pygame

from configs import GRASS, ASPHALT, BOUNDARY, FINISH_LINE, SCREEN_HEIGHT, SCREEN_WIDTH
from geometry import midpoint, segment_intersection


class Track:

    def __init__(self, track_data):
        self.layout = track_data
        self.outer_vertices = track_data.OUTER_VERTICES
        self.inner_polygons = track_data.INNER_POLYGONS
        self.checkpoints = track_data.CHECKPOINTS
        centers = [midpoint(*gate) for gate in self.checkpoints]
        self.gate_geometry = [(center, math.dist(centers[i - 1], center))
                              for i, center in enumerate(centers)]

        self.finish_line = self.checkpoints[-1]
        self.starting_position = midpoint(*self.finish_line)
        self.starting_angle = track_data.STARTING_ANGLE

        self.background = None  # Only allocate graphics on the first draw.

        # Generate walls
        self.walls = self.generate_walls(self.outer_vertices)

        for polygon in self.inner_polygons:
            self.walls.extend(self.generate_walls(polygon))

        # Precalculate wall vectors
        self.wall_vectors = []

        for (x1, y1), (x2, y2) in self.walls:
            self.wall_vectors.append(
                (x1, y1, x2 - x1, y2 - y1)
            )
        self.wall_array = np.asarray(self.wall_vectors, dtype=float).T.copy()
        # Wall start positions and direction vectors
        cx, cy, sx, sy = self.wall_array

        # Precalculate wall midpoints
        self.wall_mid_x = cx + sx / 2
        self.wall_mid_y = cy + sy / 2

        # Precalculate wall half-direction vectors
        self.wall_half_x = sx / 2
        self.wall_half_y = sy / 2
        # Precalculate collision boundaries
        self.wall_bounds = []

        for (x1, y1), (x2, y2) in self.walls:
            self.wall_bounds.append((
                min(x1, x2),
                max(x1, x2),
                min(y1, y2),
                max(y1, y2)
            ))


    def draw(self, screen):
        if self.background is None:
            self.background = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
            self._draw_background(self.background)
        screen.blit(self.background, (0, 0))
    def _draw_background(self, screen):

        screen.fill(GRASS)

        pygame.draw.polygon(
            screen, ASPHALT, self.outer_vertices
        )

        pygame.draw.polygon(
            screen, BOUNDARY, self.outer_vertices, 5
        )

        for polygon in self.inner_polygons:

            pygame.draw.polygon(screen, GRASS, polygon)

            pygame.draw.polygon(
                screen, BOUNDARY, polygon, 5
            )

        pygame.draw.line(
            screen, FINISH_LINE, *self.finish_line, width=3
        )

    def generate_walls(self, vertices):
        walls = []
        for i in range(len(vertices)):
            start = vertices[i]
            end = vertices[(i + 1) % len(vertices)]
            walls.append((start, end))
        return walls

    def check_collision(self, vehicle):

        x = vehicle.x
        y = vehicle.y
        radius = vehicle.radius
        left, right = x - radius, x + radius
        top, bottom = y - radius, y + radius

        car_edges = None

        for wall, bounds in zip(self.walls, self.wall_bounds):

            min_x, max_x, min_y, max_y = bounds

            # Broad phase
            if (
                right < min_x
                or left > max_x
                or bottom < min_y
                or top > max_y
            ):
                continue

            # Narrow phase
            if car_edges is None:
                car_edges = self.generate_walls(
                    vehicle.get_corners()
                )

            for car_start, car_end in car_edges:

                if segment_intersection(
                    car_start, car_end, *wall
                ) is not None:
                    return True

        return False
    
    def batch_collisions(self, vehicles, car_width, car_height):

        if not vehicles:
            return np.empty(0, dtype=bool)

        # Extract vehicle states
        x, y, angles = np.asarray([
            (v.x, v.y, v.angle)
            for v in vehicles
        ], dtype=float).T

        # Convert angles to radians
        angles = np.radians(angles)

        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]

        # Translate wall midpoints relative to cars
        dx = self.wall_mid_x - x[:, None]
        dy = self.wall_mid_y - y[:, None]

        # Rotate midpoints into local coordinates
        mx = dx * cos_a - dy * sin_a
        my = dx * sin_a + dy * cos_a

        # Rotate wall half-direction vectors
        wx = (
            self.wall_half_x * cos_a
            - self.wall_half_y * sin_a
        )

        wy = (
            self.wall_half_x * sin_a
            + self.wall_half_y * cos_a
        )

        # Vehicle half dimensions
        hx = car_width / 2
        hy = car_height / 2

        # Separating axis tests
        overlap_x = np.abs(mx) <= hx + np.abs(wx)

        overlap_y = np.abs(my) <= hy + np.abs(wy)

        overlap_normal = (
            np.abs(mx * wy - my * wx)
            <= hx * np.abs(wy) + hy * np.abs(wx)
        )

        # All three axes must overlap
        collisions = (
            overlap_x
            & overlap_y
            & overlap_normal
        )

        # Determine whether each car hit any wall
        return np.any(collisions, axis=1)
