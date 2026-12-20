"""Purchase permanent surface types and edit a draft of the active course."""
import math
from functools import lru_cache
import pygame as pg
from analysis_view import lines
import obstacles
from surfaces import CATALOG, TOOLS, points, placement, contains, BUDGET, CLEAR_RADIUS
from rivals import equipment, NAMES
from camera import Camera

MAP = (40,122,644,454)
GREY, BLUE, GOLD, GREEN = "#adbed4","#66deff","#ffad62","#bbfa50"


@lru_cache(None)
def marker_font():
    return pg.font.SysFont("Segoe UI",15,True)


def paint_object(view,cam,patch):
    spec = obstacles.ITEMS[patch[0]]
    a,b,r = obstacles.shape(patch)
    p,q = cam.point(a),cam.point(b)
    radius = max(4,round(cam.zoom*r))
    dark = "#101727"
    if spec.arm:
        for color,size in ((dark,radius+2),(spec.color,radius)):
            pg.draw.line(view,color,p,q,2*size)
            for tip in (p,q):
                pg.draw.circle(view,color,tip,size)
        d = pg.Vector2(0,radius).rotate(patch[3])
        for t in (.22,.50,.78):
            m = pg.Vector2(p).lerp(q,t)
            pg.draw.line(view,dark,m-d,m+d,max(2,radius//2))
    else:
        pg.draw.circle(view,dark,p,radius+2)
        pg.draw.circle(view,spec.color,p,radius)
        if patch[0]=="cone":
            pg.draw.circle(view,"white",p,max(2,radius//2))
        else:
            pg.draw.circle(view,dark,p,max(2,round(radius*.62)))
            if patch[0]=="island":
                pg.draw.circle(view,spec.color,p,max(1,radius//3))


def paint(view,cam,track,patches):
    for patch in patches:
        if patch[0] in obstacles.ITEMS:
            paint_object(view,cam,patch)
            continue
        key,x,y = patch
        spec = TOOLS[key]
        if spec.wall:
            for a,b in track.walls:
                if contains(patch,((a[0]+b[0])/2,(a[1]+b[1])/2)):
                    pg.draw.line(view,spec.color,cam.point(a),cam.point(b),max(5,round(cam.zoom*11)))
        else:
            center = cam.point((x,y))
            radius = max(3,round(cam.zoom*spec.radius))
            pg.draw.circle(view,spec.color,center,radius,3)
            pg.draw.circle(view,spec.color,center,radius-2,1)
            label = {"boost":">>","ice":"I","gravel":"G"}[key]
            img = marker_font().render(label,True,spec.color)
            view.blit(img,img.get_rect(center=center))


class Editor:
    def __init__(self,g,testing=False):
        self.testing = testing
        profile = g.test_course if testing else g.c
        self.track = equipment(("stock","stock",profile.hard))[0]
        self.cam = Camera.for_track(self.track,MAP[2:])
        self.draft = list(profile.patches)
        self.undo = []
        self.solids = False
        self.angle = 0
        self.tool = next((k for k in TOOLS if testing or k in g.c.tools),None)
        self.preview_key = None
        self.message = "Choose a tool, then click the track."
        self.review = None if testing else g.c.reviews.get(str(int(g.c.hard)))
        self.overlay = bool(self.review)


    def world(self,pos):
        return tuple(self.cam.center[i]+(pos[i]-MAP[i]-MAP[i+2]/2)/self.cam.zoom for i in (0,1))

    def click(self,pos,remove=False):
        if not pg.Rect(MAP).collidepoint(pos):
            return
        pt = self.world(pos)
        if remove or self.tool=="erase":
            near = [p for p in self.draft if contains(p,pt)]
            if not near:
                self.message = "Click a placed item to remove it."
                return
            self.undo.append(self.draft.copy())
            self.draft.remove(min(near,key=lambda p:math.dist(pt,p[1:3])))
            self.message = "Removed." if self.testing else "Removed. Points returned."
        elif self.tool:
            patch,error = placement(self.track,self.tool,pt,self.draft,unlimited=self.testing,angle=self.angle)
            if error:
                self.message = error
                return
            self.undo.append(self.draft.copy())
            self.draft.append(patch)
            self.message = "Placed. Right-click an item to remove it."

    def action(self,g,a):
        if a in ("objects","surfaces"):
            self.solids = a=="objects"
            group = obstacles.ITEMS if self.solids else TOOLS
            self.tool = next((k for k in group if self.testing or k in g.c.tools),None)
            self.message = "Choose a tool, then click the track."
        elif a in ("left","right"):
            self.angle = (self.angle + (15 if a=="right" else -15))%180
            if self.testing or "barrier" in g.c.tools:
                self.tool = "barrier"
        elif a in CATALOG:
            if not self.testing and a not in g.c.tools:
                if g.c.buy_tool(a):
                    g.save()
                else:
                    self.message = "Earn more cash to unlock this tool."
                    return
            self.tool = a
            self.solids = a in obstacles.ITEMS
            if self.solids:
                self.message = "Q / E rotate the barrier before placing." if a=="barrier" else "Click on the road. Right-click to remove."
            else:
                self.message = "Click near a wall." if TOOLS[a].wall else "Click anywhere on the road."
        elif a=="clear":
            self.undo.append(self.draft.copy())
            self.draft.clear()
            self.message = "Cleared." if self.testing else "All points returned."
        elif a=="undo" and self.undo:
            self.draft = self.undo.pop()
            self.message = "Last edit undone."
        elif a=="erase":
            self.tool = "erase"
            self.message = "Click an item to remove it."
        elif a=="overlay":
            self.overlay = not self.overlay
        elif a in ("apply","drive"):
            if self.testing:
                course = g.test_course
                course.edits[int(course.hard)] = [list(p) for p in self.draft]
                g.save_test_course()
                g.action("choose" if a=="drive" else "tune")
                return
            g.c.apply_edits(self.draft)
            g.save()
            if a=="drive":
                g.start(g.level)
            else:
                g.action("home")

    def draw(self,g):
        g.header(("Test editor   /   " if self.testing else "Editor   /   ")+self.track.layout.title)
        g.button("Surfaces","edit surfaces",40,64,135,True,not self.solids)
        g.button("Obstacles","edit objects",185,64,145,True,self.solids)
        count = f"Road {points(self.draft)}/{BUDGET}    Objects {obstacles.cost(self.draft)}/{obstacles.LIMIT}"
        if self.testing:
            count = f"{len(self.draft)} edits   /   Unlimited"
        g.text(count,680,75,17,GREEN,True,True)
        view,cam = g.road(self.track,MAP)
        center = cam.point(self.track.starting_position)
        radius = round(CLEAR_RADIUS*cam.zoom)
        pg.draw.circle(view,GREY,center,radius,1)
        for dx in range(-radius+3,radius,8):
            dy = int(math.sqrt(radius*radius-dx*dx))
            pg.draw.line(view,"#738297",(center[0]+dx,center[1]-dy),(center[0]+dx,center[1]+dy))
        paint(view,cam,self.track,self.draft)
        if self.overlay and self.review:
            lines(view,cam,self.review["traces"])
        if self.tool in CATALOG and pg.Rect(MAP).collidepoint(g.pointer):
            key = self.tool,self.angle,g.pointer,tuple(map(tuple,self.draft))
            if key!=self.preview_key:
                self.preview_key = key
                self.preview,_ = placement(self.track,self.tool,self.world(g.pointer),self.draft,unlimited=self.testing,angle=self.angle)
            if self.preview:
                paint(view,cam,self.track,[self.preview])
            else:
                pg.draw.circle(view,"#ff7582",(g.pointer[0]-MAP[0],g.pointer[1]-MAP[1]),8,2)
        for i,(k,t) in enumerate((obstacles.ITEMS if self.solids else TOOLS).items()):
            y = 78+i*99
            g.box((700,y,360,91),"#253952" if self.tool==k else "#151f31")
            g.text(t.title,714,y+7,18,t.color,True)
            g.text("Free" if self.testing else f"{t.cost} pt",714,y+32,15,GREY)
            owned = self.testing or k in g.c.tools
            label = "Selected" if self.tool==k else "Place" if owned else f"Buy  ${t.price}"
            g.button(label,"edit "+k,909,y+6,137,owned or g.c.cash>=t.price,self.tool==k)
            g.text(t.description,714,y+59,16,GREY)
        if self.solids:
            g.button("Q   −15°","edit left",700,489,111)
            g.button("E   +15°","edit right",949,489,111)
            g.text(f"{self.angle}°",855,494,21,GREEN,True)
            g.text("Each driver gets fresh objects every lap.",709,543,16,GREY)
        g.text(self.message,40,582,16,BLUE)
        if self.review:
            name = NAMES[self.review["level"]]
            g.text("Last race   /   You",700,580,16,GREEN)
            g.text(name,854,580,16,GOLD)
        g.button("Undo","edit undo",40,618,92,bool(self.undo))
        g.button("Erase","edit erase",140,618,93,True,self.tool=="erase")
        g.button("Clear","edit clear",241,618,92,bool(self.draft))
        if self.testing:
            g.button("Discard edits","tune",360,618,185)
            g.button("Apply","edit apply",700,618,114)
            g.button("Apply & race","edit drive",824,618,236,True,True)
            return
        g.button("Hide lines" if self.overlay else "Show lines","edit overlay",341,618,140,bool(self.review))
        g.button("Discard edits","home",489,618,160)
        g.button("Apply","edit apply",700,618,114)
        g.button("Apply & practice","edit drive",824,618,236,True,True)

