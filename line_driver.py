"""Pure pursuit with an evolvable line and grip and braking allowances."""
import math
import numpy as np
from layouts import ReferenceDriver
from physics import STANDARD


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

    def __call__(self, obs, car):
        offset = self.path-(car.x,car.y)
        index = int(np.argmin(np.einsum("ij,ij->i",offset,offset)))
        ahead = round(max(self.minimum,car.speed*self.look))
        x,y = self.points[(index+ahead)%len(offset)]
        dx,dy = x-car.x,y-car.y
        angle = math.radians(car.angle)
        lateral = -dx*math.sin(angle)-dy*math.cos(angle)
        turn = math.atan2(2*self.physics.wheelbase*lateral,dx*dx+dy*dy)
        steering = math.degrees(turn)/self.physics.steering
        throttle = (self.speeds[(index+2)%len(offset)]-car.speed)/10
        return max(-1,min(1,throttle)), max(-1,min(1,steering))
