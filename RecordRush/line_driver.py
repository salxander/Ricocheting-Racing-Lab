"""Pure pursuit with an evolvable line and grip and braking allowances."""
import math
import numpy as np
from layouts import ReferenceDriver
from physics import STANDARD
from routing import lanes
from obstacles import ITEMS, shape


class LineDriver:
    def __init__(self, layout, params, physics=STANDARD):
        top, grip, braking, anticipation, smooth, inset = params
        self.physics = physics
        top *= physics.max_speed / STANDARD.max_speed
        ref = ReferenceDriver(layout, physics)
        path = ref.path
        # Gaussian smoothing shifts the target towards the apex.
        freq = np.fft.rfftfreq(len(path), ref.spacing)
        kernel = np.exp(-.5*(2*np.pi*freq*smooth)**2)
        line = np.fft.irfft(np.fft.rfft(path, axis=0)*kernel[:,None], n=len(path), axis=0)
        delta = line-path
        distance = np.linalg.norm(delta,axis=1)
        # Normalize the offset so the most aggressively cut apex reaches inset.
        gain = inset/max(distance.max(),1e-8)
        self.path = path+delta*gain
        self.look = anticipation/ref.spacing
        self.minimum = 45/ref.spacing
        u = np.roll(self.path, 10, axis=0)-self.path
        v = np.roll(self.path,-10, axis=0)-self.path
        lengths = [np.linalg.norm(edge,axis=1) for edge in (u,v,u-v)]
        curvature = 2*np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/np.maximum(np.prod(lengths,axis=0),1e-8)
        limits = np.minimum(top**2,grip*physics.grip/np.maximum(curvature,1e-8))
        ds = np.linalg.norm(np.roll(self.path,-1,axis=0)-self.path,axis=1)
        for _ in range(2):
            for i in reversed(range(len(limits))):
                limits[i] = min(limits[i], limits[(i+1)%len(limits)]+2*braking*physics.brake_power*ds[i])
        self.speeds = np.sqrt(limits).tolist()
        self.points = self.path.tolist()
        self.base_speeds = self.speeds
        self.base_points = self.points
        self.tactic = 1.
        self.center = path
        self.road_width = layout.road_width
        self.route = self.path
        self.hazards = None
        self.spacing = ref.spacing
        self.anchor = None
        self.back_until = None
        self.escape_turn = 0.
        self.attempts = 0

    def observe(self, patches):
        """Shape the target line only around reported patches."""
        self.points = self.base_points
        self.speeds = self.base_speeds
        self.route = self.path
        self.hazards = None
        if not patches:
            return
        points = self.path.copy()
        speeds = np.array(self.base_speeds)
        solids = [shape(p) for p in sorted(patches) if p[0] in ITEMS]
        for patch in sorted(patches):
            if patch[0] in ITEMS or not self.tactic:
                continue
            kind,x,y = patch
            offset = self.center - (x,y)
            idx = int(np.argmin(np.einsum("ij,ij->i",offset,offset)))
            tangent = self.center[(idx+1)%len(points)]-self.center[idx-1]
            normal = np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
            side = -offset[idx].dot(normal)
            delta = (np.arange(len(points))-idx+len(points)//2)%len(points)-len(points)//2
            blend = np.exp(-.5*(delta/21)**2)*self.tactic
            if kind=="boost":
                target = np.clip(side,-38,38)
            elif kind=="bounce" and self.tactic>1:
                target = np.sign(side)*49
            else:
                target = -43 if side>=0 else 43
            if kind=="ice":
                speeds *= 1-.22*np.exp(-.5*((delta+17)/22)**2)*self.tactic
            points += (self.center+normal*target-points)*np.minimum(1,blend[:,None])
        if solids:
            # Distinct search candidates try different passing sides and speeds.
            bias = {0.: -.64, .55: .64, .75: -.3, 1.25: .3}.get(self.tactic,0.)
            route = lanes(self.center,self.road_width,solids, self.physics.width/2+6,points,bias)
            if route is None:
                route = lanes(self.center,self.road_width,solids, self.physics.width/2+2,points,bias)
            if route is not None:
                path,near = route
                mix = np.clip((near-160)/145,0,1)
                mix = (mix*mix*(3-2*mix))[:,None]
                points = (1-mix)*path+mix*points
                self.route = self.center
                self.hazards = near
                # Plan braking before sharp lane changes, not at the object.
                target = 185+45*self.tactic
                ahead = np.maximum(0,near-90)
                cap = np.sqrt(target**2+1.4*self.physics.brake_power*ahead)
                speeds = np.minimum(speeds,cap)
        self.points = points.tolist()
        self.speeds = speeds.tolist()

    def recovery(self, car, index):
        # Measure travel from observations, not requested throttle or predicted speed.
        now = car.lap_time
        if self.back_until is not None:
            if self.back_until - 1.15 <= now < self.back_until:
                return -1., self.escape_turn
            self.back_until = None
            self.anchor = None
        if self.anchor is None or now < self.anchor[2]:
            self.anchor = (car.x,car.y,now)
        elif now - self.anchor[2] >= .75:
            travel = math.hypot(car.x-self.anchor[0],car.y-self.anchor[1])
            self.anchor = (car.x,car.y,now)
            if travel < 12:
                tangent = self.center[(index+5)%len(self.center)] - self.center[index-5]
                desired = math.degrees(math.atan2(-tangent[1],tangent[0]))
                error = (desired-car.angle+180)%360-180
                # Reversing inverts steering. Back off the wall toward the track tangent.
                self.escape_turn = -math.copysign(1.,error)
                self.back_until = now + 1.1
                self.attempts += 1
                return -1.,self.escape_turn

    def __call__(self, obs, car):
        offset = self.route-(car.x,car.y)
        index = int(np.argmin(np.einsum("ij,ij->i",offset,offset)))
        if self.physics.reverse_speed:
            escape = self.recovery(obs if obs is not None else car,index)
            if escape is not None:
                return escape
        ahead = round(max(self.minimum,car.speed*self.look))
        if self.hazards is not None and self.hazards[index]<220:
            ahead = round(max(31,car.speed*.145)/self.spacing)
        x,y = self.points[(index+ahead)%len(offset)]
        dx,dy = x-car.x,y-car.y
        angle = math.radians(car.angle)
        lateral = -dx*math.sin(angle)-dy*math.cos(angle)
        turn = math.atan2(2*self.physics.wheelbase*lateral,dx*dx+dy*dy)
        steering = math.degrees(turn)/self.physics.steering
        throttle = (self.speeds[(index+2)%len(offset)]-car.speed)/10
        return max(-1,min(1,throttle)), max(-1,min(1,steering))
