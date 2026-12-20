"""Career racing lines and comparison of the fastest valid laps."""
import pygame as pg
from telemetry import compare
from rivals import NAMES

GREEN, ORANGE, GREY, WHITE = "#bbfa50","#ffad62","#adbed4","#f3f7ff"


def lines(view, cam, traces, marks=True):
    for i,trace in enumerate(traces):
        if not trace:
            continue
        color = (GREEN,ORANGE)[i]
        path = [cam.point(p) for p in trace["points"]]
        if len(path)>1:
            pg.draw.lines(view,color,False,path,2 if i else 3)
        if marks:
            for p in trace["brakes"]:
                pg.draw.circle(view,color,cam.point(p),5,1)
            for p in trace["hits"]:
                x,y = cam.point(p)
                for d in (-4,4):
                    pg.draw.line(view,color,(x-4,y+d),(x+4,y-d),3)


def report(g):
    archived = g.page == "review"
    if archived:
        from types import SimpleNamespace
        r = SimpleNamespace(**g.editor.review)
        track = g.editor.track
        seen = r.seen
        g.header("Last race   /   "+track.layout.title)
    else:
        r = g.r
        seen = len(r.seen)
        track = r.world[0]
        g.header("Race analysis")
    view,cam = g.road(track,(40,82,660,524))
    from editor import paint
    paint(view,cam,track,r.patches)
    lines(view,cam,r.traces)
    for index,(a,b) in enumerate(track.checkpoints):
        x,y = cam.point(a)
        pg.draw.circle(view,"#0b101c",(x,y),11)
        g.text(index+1,40+x-(8 if index>=9 else 4),82+y-10,14,WHITE,True)
    g.box((716,82,344,524))
    g.text("Fastest valid laps",734,96,23,WHITE,True)
    for i,name in enumerate(("You",NAMES[r.level])):
        y = 146+88*i
        trace = r.traces[i]
        ticks = (r.best,r.target)[i]
        g.text(name,734,y,20,(GREEN,ORANGE)[i],True)
        g.text(f"{ticks/60:.2f} s" if ticks else "No lap",1038,y,20,WHITE,True,True)
        if trace:
            objects = trace.get("obstacle_hits",0)
            g.text(f'{trace["speed"]} px/s avg  /  {len(trace["hits"])-objects} wall  /  {objects} object hits',734,y+33,15,GREY)
    sectors = compare(*r.traces)
    if sectors:
        g.text("Time gained per section",734,329,19,WHITE,True)
        for i,(label,sign) in enumerate((("You", -1),("Rival",1))):
            gate,delta = max(sectors,key=lambda s:sign*s[1])
            line = f"{label} gained {abs(delta):.2f}s to gate {gate}" if sign*delta>0 else f"{label} gained no time"
            g.text(line,734,367+i*32,16,(GREEN,ORANGE)[i],True)
    g.text(f"Line changes   {r.changes}",734,462,17,GREY)
    g.text(f"Edits seen   {seen} / {len(r.patches)}",734,495,17,GREY)
    g.text("○   Brake start       ×   Impact",734,554,17,WHITE)
    if archived:
        g.button("Back to editor","backedit",40,623,205,True,True)
    else:
        g.button("Results","results",40,623,150)
        g.button("Track editor","editor",204,623,175,True,True)
    g.text("Each section ends at the numbered gate.",1060,634,17,GREY,False,True)

