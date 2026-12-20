"""Delayed observations and discrete control updates for career rivals."""
from collections import deque
from copy import copy
from configs import FIXED_DT
from surfaces import visible

# Reaction time in ticks, time between decisions, sight distance, steering increments.
PROFILES = ((15,6,240,16),(9,3,320,32),(6,2,390,64),(0,1,0,0))


class Reaction:
    def __init__(self, level, driver, patches=(), seen=(), instant=False):
        self.delay,self.interval,self.reach,self.steps = PROFILES[level]
        if instant:
            self.delay,self.interval = 0,1
        self.driver = driver
        self.patches = patches
        self.seen = set(seen)
        self.history = deque(maxlen=self.delay+1)
        self.ticks = 0
        self.action = (1.,0.)
        self.driver.observe(self.seen)

    def __call__(self, obs, car):
        if not self.delay:
            if self.reach and len(self.seen)<len(self.patches):
                before = len(self.seen)
                self.seen.update(p for p in self.patches if visible(car,p,self.reach))
                if len(self.seen)!=before:
                    self.driver.observe(self.seen)
            return self.driver(None,car)
        self.history.append((copy(car),self.action))
        if self.ticks % self.interval == 0 and len(self.history)>self.delay:
            past = self.history[0][0]
            before = len(self.seen)
            self.seen.update(p for p in self.patches if visible(past,p,self.reach))
            if len(self.seen)!=before:
                self.driver.observe(self.seen)
            # Extrapolate intended movement from the old observation. Collisions
            # and unexpected grip changes cannot be corrected until observed.
            predicted = copy(past)
            for i in range(1,len(self.history)):
                predicted.update(*self.history[i][1],FIXED_DT)
            throttle, steer = self.driver(past,predicted)
            self.action = throttle,round(steer*self.steps)/self.steps
        self.ticks += 1
        return self.action

