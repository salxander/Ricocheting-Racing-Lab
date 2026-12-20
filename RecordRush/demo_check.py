import os
os.environ["SDL_VIDEODRIVER"]=os.environ["SDL_AUDIODRIVER"]="dummy"
from game import *
from unittest.mock import patch
from surfaces import TOOLS
from rivals import LineDriver,BASE
pg.init()
with patch.object(Career,"load",return_value=Career(cash=500,unlocked=3,tools=list(TOOLS))),patch.object(Career,'save'):
    g=Game(None)
    def screen(name):
        g.draw()
        pg.image.save(g.screen,"screenshots/"+name+".png")
    g.action("editor")
    for j,k in enumerate(("ice","gravel","boost","sticky")):
        g.action('edit '+k)
        t=g.editor.track
        a,b=t.checkpoints[2+j*3]
        p=a if j==3 else ((a[0]+b[0])/2,(a[1]+b[1])/2)
        x,y=g.editor.cam.point(p)
        g.editor.click((editor.MAP[0]+x,editor.MAP[1]+y))
        print(g.editor.message)
    g.action("edit apply")
    screen("v38")
    g.start(1)
    r=g.r
    d=LineDriver(r.world[0].layout,BASE[2],r.world[1])
    for i in range(1500):
        g.step(d(None,r.player.car))
        if r.best:break
    print(r.best)
    r.release()
    g.action("lines")
    for i in range(3600):
        g.step(d(None,r.player.car))
        if i==700:screen("live")
        if g.page=="results":break
    if g.page!="results":r.finish(False);g.result()
    print(r.best,r.target,len(r.seen))
    screen("finish")
    g.action("analysis")
    screen("analysis")
    g.action("editor")
    screen("editor")

