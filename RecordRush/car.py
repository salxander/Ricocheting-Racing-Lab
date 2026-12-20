import math
from functools import cached_property
import pygame
from geometry import rotate_point, segment_intersection, midpoint, ray_intersection
from configs import MAX_SPEED, SENSOR_ANGLES, SENSOR_LENGTH
from physics import STANDARD

class Car:

    def __init__(self, x, y, angle, color, physics=STANDARD):
        self.physics = physics
        self.controls = (0.0, 0.0)
        self.reverse_wait = 0.
        self.x = x
        self.y = y
        self.angle = angle
        self.color = color
        self.speed = 0
        self.next_checkpoint = 0
        self.laps = 0
        self.lap_time = 0.0
        self.best_lap = None
        self.previous_position = (x, y)
        self.alive = True
        self.fitness = 0.0
        self.last_lap_time = None
        self.radius = math.hypot(physics.length / 2, physics.width / 2)

    @cached_property
    def surface(self):
        # Training, evaluation and invisible cars need no Pygame resources.
        surface = pygame.Surface((self.physics.length, self.physics.width), pygame.SRCALPHA)
        pygame.draw.rect(surface, self.color, surface.get_rect(), border_radius=min(surface.get_size())//2)
        pygame.draw.circle(surface, (255,255,255), (self.physics.length//4,self.physics.width//2), max(1,self.physics.width//6))
        return surface

    def ground_speed(self, dt):
        return math.dist(self.previous_position, (self.x, self.y))/dt

    def speed_label(self):
        speed = self.ground_speed(1/60)
        gear = "REV " if self.speed < 0 else ""
        return f"{gear}{speed:.0f} px/s"

    def _drive_with_reverse(self, throttle, dt, surface):
        p = self.physics
        if throttle >= 0 or self.speed > 0:
            self.reverse_wait = 0.
        if throttle < 0:
            if self.speed > 0:
                self.speed = max(0., self.speed + throttle*p.brake_power*dt)
            elif self.speed < 0 or self.reverse_wait >= .25 - 1e-9:
                self.speed += throttle * min(220.,p.acceleration*.65) * dt
            else:
                self.reverse_wait += dt
        elif throttle > 0:
            if self.speed < 0:
                self.speed = min(0.,self.speed + throttle*p.brake_power*dt)
            else:
                self.speed += p.acceleration*throttle*dt
        else:
            self.speed = math.copysign(max(0.,abs(self.speed)-p.friction*dt),self.speed)
        if surface == "boost" and self.speed >= 0 and throttle >= 0:
            self.speed += 950*dt
        elif surface == "gravel":
            self.speed -= self.speed*2.6*dt
        self.speed = max(-p.reverse_speed,min(self.speed,p.max_speed))

    def update(self, throttle, steering, dt, surface=None):
        physics = self.physics
        # Ramp up from neutral. Release immediately so a tap cannot keep turning.
        if physics.steering_response:
            previous = self.controls[1]
            start = abs(previous) if previous * steering > 0 else 0
            steering = math.copysign(min(abs(steering), start + dt / physics.steering_response), steering)
        self.controls = (throttle, steering)
        self.previous_position = (self.x, self.y)
        self.lap_time += dt  # Update lap time
        
        if physics.reverse_speed:
            self._drive_with_reverse(throttle,dt,surface)
        else:
            if throttle > 0:
                self.speed += physics.acceleration * throttle * dt
            elif throttle < 0:
                self.speed += physics.brake_power * throttle * dt
            else:
                self.speed -= physics.friction * dt
    
            if surface == "boost":
                self.speed += 950 * dt
            elif surface == "gravel":
                self.speed -= self.speed * 2.6 * dt
            self.speed = max(0, min(self.speed, physics.max_speed))
             
        # Calculate steering angle and angular velocity
        steering_angle = math.radians(steering * physics.steering)
        if self.speed != 0:
            angular_velocity = (self.speed / physics.wheelbase) * math.tan(steering_angle)
            max_angular_velocity = physics.grip / abs(self.speed)
            if surface == "ice":
                max_angular_velocity *= .35
            angular_velocity = math.copysign(min(abs(angular_velocity), max_angular_velocity), angular_velocity)
            # Reduce commanded yaw even when grip is already limiting the turn.
            angular_velocity = physics.steering_rate(abs(self.speed), angular_velocity)
        else:
            angular_velocity = 0

        # Update car angle based on angular velocity
        self.angle += math.degrees(angular_velocity) * dt

        

        radians = math.radians(self.angle)
        velocity = self.speed * math.cos(radians), self.speed * math.sin(radians)  # polar to cartesian
        
        self.x += velocity[0] * dt
        self.y -= velocity[1] * dt  # Subtract because the y-axis is inverted in Pygame

        

    def check_checkpoint(self, checkpoints, path=None):
        endpoint_1, endpoint_2 = checkpoints[self.next_checkpoint]
        previous = midpoint(*checkpoints[self.next_checkpoint-1])
        gx, gy = endpoint_2[0]-endpoint_1[0], endpoint_2[1]-endpoint_1[1]

        def side(point):
            return gx*(point[1]-endpoint_1[1])-gy*(point[0]-endpoint_1[0])

        approach = side(previous)
        if path is None:
            path = (self.previous_position, (self.x, self.y))
        for a,b in zip(path,path[1:]):
            if approach*(side(b)-side(a)) >= 0:
                continue
            if segment_intersection(a,b,endpoint_1,endpoint_2) is not None:
                break
        else:
            return False

        self.next_checkpoint = (self.next_checkpoint + 1) % len(checkpoints)

        if self.next_checkpoint == 0:
            self.laps += 1
            self.last_lap_time = self.lap_time

            if self.best_lap is None or self.lap_time < self.best_lap:
                self.best_lap = self.lap_time

            self.lap_time = 0.0

        return True
        

    def draw(self, screen):
        rotated_car = pygame.transform.rotate(self.surface, self.angle)
        car_rect = rotated_car.get_rect()
        car_rect.center = (self.x, self.y)

        screen.blit(rotated_car, car_rect.topleft)

    def get_corners(self):
        """Get the corners of the car's bounding box."""
        half_length = self.physics.length / 2
        half_width = self.physics.width / 2

        # Define the corners relative to the center of the car
        corners = [
            (half_length, half_width),   # Front-right
            (half_length, -half_width),  # Front-left
            (-half_length, -half_width), # Rear-left
            (-half_length, half_width)   # Rear-right
        ]

        # Rotate and translate corners to the car's position and orientation
        rotated_corners = []
        for corner in corners:
            rotated_corner = rotate_point(corner, math.radians(self.angle))
            translated_corner = (
                rotated_corner[0] + self.x,
                rotated_corner[1] + self.y
            )
            rotated_corners.append(translated_corner)

        return rotated_corners



    def reset(self, x, y, angle):
        self.controls = (0.0, 0.0)
        self.reverse_wait = 0.
        self.x = x
        self.y = y
        self.angle = angle
        self.speed = 0

        self.previous_position = (x, y)
        self.next_checkpoint = 0
        self.lap_time = 0.0

        self.alive = True
        self.fitness = 0.0

    def cast_ray(self, relative_angle, walls):
        angle = math.radians(self.angle + relative_angle)
        length = SENSOR_LENGTH

        end_x = self.x + math.cos(angle) * length
        end_y = self.y - math.sin(angle) * length

        closest_sensor_distance = SENSOR_LENGTH
        closest_sensor_point = (end_x, end_y)

        for wall in walls:
            intersection = segment_intersection((self.x, self.y), (end_x, end_y), wall[0], wall[1]) # Check if the ray intersects with the wall
            if intersection is not None: # If the ray intersects with the wall
                distance = math.dist((self.x, self.y), intersection) # Calculate the distance between the car and the intersection
                if distance < closest_sensor_distance:
                    closest_sensor_distance = distance    # Update the closest sensor distance
                    closest_sensor_point = intersection # Update the closest sensor point
        return closest_sensor_distance, closest_sensor_point

    def get_sensors(self, walls):
            sensors = []
            for angle in SENSOR_ANGLES:
                distance, point = self.cast_ray(angle, walls)
                sensors.append((angle, distance, point))
            return sensors
    def get_observation(self, wall_vectors):
        observation = []

        for relative_angle in SENSOR_ANGLES:

            angle = math.radians(self.angle + relative_angle)

            rx = math.cos(angle) * SENSOR_LENGTH
            ry = -math.sin(angle) * SENSOR_LENGTH

            closest = 1.0

            for cx, cy, sx, sy in wall_vectors:

                t = ray_intersection(
                    self.x, self.y,
                    rx, ry,
                    cx, cy,
                    sx, sy
                )

                if t is not None and t < closest:
                    closest = t

            observation.append(closest)

        observation.append(min(self.speed / MAX_SPEED, 1.0))

        return observation

    def calculate_fitness(self, checkpoints, gate_geometry=None):

        # Count all completed checkpoints across every lap
        completed = (
            self.laps * len(checkpoints)
            + self.next_checkpoint
        )

        if gate_geometry is None:
            previous = midpoint(*checkpoints[self.next_checkpoint - 1])
            next_midpoint = midpoint(*checkpoints[self.next_checkpoint])
            total_distance = math.dist(previous, next_midpoint)
        else:
            next_midpoint, total_distance = gate_geometry[self.next_checkpoint]

        remaining_distance = math.dist(
            (self.x, self.y),
            next_midpoint
        )

        # Calculate fractional progress toward the next checkpoint
        progress = 1 - remaining_distance / total_distance

        progress = max(0, min(1, progress))

        return 1000 * (completed + progress)

