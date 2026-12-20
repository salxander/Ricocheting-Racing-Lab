"""Find a connected, car-wide corridor through the known solids on a circuit."""
import numpy as np


def lanes(center, road_width, shapes, clearance, preferred=None, bias=0.):
    """Sample lateral offsets, then find a low-cost loop by dynamic programming.

    Shapes are (endpoint, endpoint, radius) tuples in world coordinates.
    Endpoints coincide for round objects. The protected grid anchors the loop.
    """
    half = road_width/2 - clearance
    if half <= 0:
        return None
    tangent = np.roll(center,-1,axis=0)-np.roll(center,1,axis=0)
    normal = tangent[:,[1,0]]*[-1,1]/np.linalg.norm(tangent,axis=1)[:,None]
    # Sample every ~15 px, including intermediate points for clearance.
    stride = 3
    offsets = np.linspace(-half,half,31)
    count = len(center)
    free = np.full((count,len(offsets)),100.)
    proximity = np.full(count,1000.)
    for a,b,radius in shapes:
        a,b = np.asarray(a),np.asarray(b)
        v = b-a
        d = np.linalg.norm(center-(a+b)*.5,axis=1)
        proximity = np.minimum(proximity,d)
        rows = np.where(d<half+radius+clearance+np.linalg.norm(v)/2+20)[0]
        if not len(rows):
            continue
        delta = center[rows,None,:]+normal[rows,None,:]*offsets[None,:,None]-a
        if v@v:
            delta -= np.clip((delta@v)/(v@v),0,1)[:,:,None]*v
        free[rows] = np.minimum(free[rows],np.linalg.norm(delta,axis=2)-radius)
    # Avoid jumping through short obstacles between samples.
    safe = np.minimum(np.minimum(free,np.roll(free,1,axis=0)),np.roll(free,-1,axis=0))
    valid = safe[::stride] >= clearance
    if preferred is None:
        preferred = center
    target = np.sum((preferred-center)*normal,axis=1)
    near = np.clip((260-proximity)/150,0,1)
    target = target*(1-near) + bias*near*half
    cost = ((offsets[None,:]-target[::stride,None])/half)**2
    cost += .06*np.maximum(0,clearance+7-safe[::stride])**2
    cost[~valid] = np.inf
    shift = np.abs(offsets[:,None]-offsets[None,:])
    transition = .042*shift**2
    transition[shift>8] = np.inf
    first = len(offsets)//2
    scores = np.full(len(offsets),np.inf)
    scores[first] = 0.
    parents = []
    for row in cost[1:]:
        trial = scores[:,None]+transition
        parents.append(trial.argmin(axis=0))
        scores = trial.min(axis=0)+row
    if not np.isfinite(scores[first]):
        return None
    path = [first]
    for prev in reversed(parents):
        path.append(prev[path[-1]])
    lateral = np.interp(np.arange(count),np.arange(0,count,stride),offsets[path[::-1]])
    # Smooth the lane change then retain clearance at each obstacle.
    smooth = np.zeros_like(lateral)
    weights = np.exp(-.5*(np.arange(-12,13)/5)**2)
    for i,w in enumerate(weights/weights.sum()):
        smooth += w*np.roll(lateral,i-12)
    limited = np.clip((clearance+9-free.min(axis=1))/9,0,1)
    lateral = limited*lateral+(1-limited)*smooth
    return center+normal*lateral[:,None],proximity

