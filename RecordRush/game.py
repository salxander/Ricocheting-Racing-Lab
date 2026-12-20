"""Record Rush desktop game."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import sin, pi
from array import array
from time import perf_counter
import pygame as pg

from camera import Camera
from challenge import Career, Round, TRACK_PRICE, REVERSE_PRICE, DURATION, Vehicle
from rivals import equipment, NAMES
import tuning
import editor
import analysis_view
import test_menu
from garage import CATALOGS, CARS, WALLS

BG, CARD, EDGE = "#0b101c", "#151f31", "#29384e"
WHITE, GREY, LIME, GOLD, BLUE = "#f3f7ff", "#adbed4", "#bbfa50", "#ffad62", "#66deff"
SIZE = 1100, 700
PHASE = dict(practice="Practice", defend="Defend", ready="Last Chance",
             comeback="Last Chance", warmup="Warm-up", results="Results")


def seconds(ticks):
    return f"{ticks / 60:.2f} s" if ticks is not None else "—"


@lru_cache(None)
def font(size, bold):
    return pg.font.SysFont("Segoe UI", size, bold)


def sounds():
    if not pg.mixer.get_init():
        return []
    bank = []
    for freq in (440, 660, 230, 880, 150):
        wave = array("h")
        for i in range(8820):
            amplitude = 5200 * (1-i/8820)
            value = int(amplitude*sin(2*pi*freq*i/44100))
            wave.extend([value, value])
        bank.append(pg.mixer.Sound(buffer=wave))
    return bank


class Game:
    def __init__(self, pool):
        font.cache_clear()
        editor.marker_font.cache_clear()
        self.live_lines = False
        self.pool = pool
        self.screen = pg.Surface(SIZE)
        self.bank = sounds()
        self.c = Career.load()
        self.test_muted = None
        self.level = self.c.unlocked
        self.page = "home"
        self.r = None
        self.buttons = []
        self.pointer = (-1, -1)
        self.follow = False
        self.settings = tuning.load_settings()
        self.library = tuning.Library()
        self.test_course = tuning.TestCourse.load()
        self.test_slot = 0
        self.selected = next((k for k,v in self.library.presets.items() if v==self.settings),None)
        self.offset = 0
        self.draft = ""
        self.tab = 0
        self.shop_tab = 0
        self.drag = None
        self.cache = {}
        self.warning = ""
        self.frames = []
        self.debt = 0

    def save(self):
        try:
            self.c.save()
            self.warning = ""
        except OSError:
            self.warning = "Save failed. Check write access to the save folder."

    def save_test_course(self):
        try:
            self.test_course.save()
            self.warning = ""
        except OSError:
            self.warning = "Could not save test layout."

    def in_test(self):
        return (self.page in ("testshop","testeditor","tune","naming","presets","history","overwrite","delete","comparison","choose")
                or isinstance(self.r,(tuning.TimeTrial,tuning.TestDrive)))

    def muted(self):
        return self.test_muted if self.in_test() and self.test_muted is not None else self.c.muted

    def play(self, index):
        if self.bank and not self.muted():
            self.bank[index].play()

    def text(self, s, x, y, size=18, color=WHITE, bold=False, right=False):
        img = font(size, bold).render(str(s), True, color)
        self.screen.blit(img, (x-img.get_width() if right else x, y))

    def box(self, rect, color=CARD, radius=14):
        pg.draw.rect(self.screen, color, rect, border_radius=radius)

    def button(self, label, action, x, y, w, active=True, primary=False):
        rect = pg.Rect(x, y, w, 48)
        hover = active and rect.collidepoint(self.pointer)
        fill = WHITE if hover else LIME if active and primary else EDGE if active else BG
        self.box(rect, fill, 9)
        color = BG if hover or primary and active else WHITE if active else GREY
        self.text(label, x+16, y+10, 18, color, True)
        if active:
            self.buttons.append((rect, action))

    def start(self, level):
        if self.r:
            self.r.close()
        self.level = level
        self.r = Round(self.c, level, self.pool)
        self.page = "race"
        self.frames.clear()
        self.debt = 0

    def action(self, a):
        r = self.r
        self.drag = None
        if a=="testeditor":
            self.editor = editor.Editor(self,testing=True)
            self.page = "testeditor"
        elif a=="testlayout":
            self.test_course.hard = not self.test_course.hard
            self.save_test_course()
        elif a=="testreaction":
            self.test_course.instant = not self.test_course.instant
            self.save_test_course()
        elif a.startswith("testslot "):
            self.test_slot = int(a[-1])
        elif a.startswith("testpart "):
            _,slot,key = a.split()
            self.settings.update(tuning.garage_values(int(slot),key))
            self.selected = None
        elif a=="backedit":
            self.page="editor"
        elif a=="editor":
            self.editor = editor.Editor(self)
            self.page = "editor"
        elif a.startswith("edit "):
            self.editor.action(self,a.split()[1])
        elif a=="lines":
            self.live_lines = not self.live_lines
        elif a in ("presets","history","naming","savepreset","store","erase","choose",
                 "next","prev","launch") or a.startswith(("load ","delete ","restore ","trial ")):
            if isinstance(r,tuning.TimeTrial) and r.phase=="results":
                self.r = None
            try:
                test_menu.action(self,a)
            except OSError:
                self.warning = "Could not save test data. Check the save folder."
        elif a == "camera":
            self.follow = not self.follow
        elif a == "tune":
            if r:
                r.close()
            current = r.best if isinstance(r, tuning.TestDrive) else None
            if current:
                self.previous = current
            self.r = None
            self.page = "tune"
        elif a in ("handling", "body", "steering"):
            self.tab = ("handling", "body", "steering").index(a)
        elif a == "defaults":
            self.selected = None
            self.settings = tuning.DEFAULTS.copy()
        elif a.startswith(("plus ", "minus ")):
            op, k = a.split()
            delta = tuning.FIELDS[k][3] * (1 if op == "plus" else -1)
            self.settings[k] = tuning.adjust(k, self.settings[k]+delta)
        elif a == "test":
            try:
                tuning.save_settings(self.settings)
                self.warning = ""
            except OSError:
                self.warning = "Test settings could not be saved."
            self.r = tuning.TestDrive(self.settings,self.test_course)
            self.debt = 0
            self.page = "race"
        elif a == "mute" and self.in_test():
            self.test_muted = not self.muted()
        elif a == "mute":
            self.c.muted = not self.c.muted
            self.save()
        elif a == "reset":
            self.c = Career()
            self.level = 0
            self.save()
            self.page = "home"
        elif a == "start":
            self.start(self.level)
        elif a.startswith("race"):
            self.start(int(a[-1]))
        elif a.startswith("shelf "):
            self.shop_tab = int(a[-1])
        elif a.startswith("equip "):
            _, slot, key = a.split()
            if self.c.equip(int(slot),key):
                self.save()
        elif a == "reverse":
            if self.page == "testshop":
                self.settings["reverse_speed"] = 0 if self.settings["reverse_speed"] else 150
            elif self.page == "shop" and self.c.toggle_reverse():
                self.save()
        elif a == "layout":
            self.c.toggle_track()
            self.save()
        elif a == "release" and not isinstance(r, tuning.TestDrive):
            r.release()
            self.play(0)
        elif a == "watch":
            r.watch()
        elif a == "recover":
            if r.phase == "comeback":
                r.tries -= 1
                if not r.tries:
                    r.finish(False)
                    self.result()
                    return
            r.player = Vehicle(*r.world)
        elif a == "resume":
            self.page = "race"
        else:
            if a == "home" and r:
                r.close()
                self.r = None
                if not isinstance(r, (tuning.TestDrive,tuning.TimeTrial)):
                    self.save()
            self.page = a

    def key(self, key):
        if self.page in ("editor","testeditor") and self.editor.solids and key in (pg.K_q,pg.K_e):
            self.action("edit left" if key==pg.K_q else "edit right")
            return
        if self.page=="naming":
            if key==pg.K_BACKSPACE:
                self.draft = self.draft[:-1]
            elif key==pg.K_RETURN:
                self.action("savepreset")
            elif key==pg.K_ESCAPE:
                self.action("tune")
            return
        if key == pg.K_m:
            self.action("mute")
        elif key == pg.K_ESCAPE:
            self.action({"testshop":"tune","testeditor":"tune","race":"pause", "pause":"resume","analysis":"results","review":"backedit","choose":"tune","presets":"tune",
                         "history":"tune","delete":"presets","overwrite":"tune","comparison":"tune"}.get(self.page, "home"))
        elif self.page == "race":
            r = self.r
            if key == pg.K_l and not self.in_test():
                self.action("lines")
            elif key == pg.K_c:
                self.action("camera")
            elif key == pg.K_t and isinstance(r, (tuning.TestDrive,tuning.TimeTrial)):
                self.action("tune")
            elif isinstance(r,tuning.TimeTrial):
                if key == pg.K_SPACE and r.phase=="grid":
                    self.action("launch")
            elif key == pg.K_SPACE and r.phase == "practice" and r.best and not isinstance(r, tuning.TestDrive):
                self.action("release")
            elif key == pg.K_SPACE and r.phase == "ready":
                self.action("watch")
            elif key == pg.K_TAB and r.phase == "defend":
                self.action("watch")
            elif key == pg.K_r and not r.watching:
                self.action("recover")
        elif key == pg.K_RETURN:
            if self.page == "tune":
                self.action("test")
            elif self.page in ("home", "results"):
                self.action("start")
            elif self.page == "pause":
                self.action("resume")

    def result(self):
        if isinstance(self.r,tuning.TimeTrial):
            self.page = "comparison"
            self.summary = self.r.summary()
            self.play(1)
            try:
                self.library.log(self.summary)
            except OSError:
                self.warning = "Result could not be saved."
            return
        self.page = "results"
        self.play(3 if self.r.won else 4)
        self.save()
        if self.frames:
            ms = sorted(self.frames)
            print(f"Frame interval p95 {ms[int(.95*len(ms))]:.1f} ms, late plans {self.r.late}")

    def advance(self, elapsed, controls):
        self.debt += min(.25, elapsed)*60
        while self.debt >= 1 and self.page == "race":
            self.step(controls)
            self.debt -= 1

    def step(self, controls):
        r = self.r
        before, best = r.phase, r.best
        r.tick(controls)
        if r.phase == "results":
            self.result()
        elif before != r.phase:
            self.play(2 if r.phase in ("ready", "comeback") else 1)
        elif best != r.best:
            self.play(1)

    def road(self, track, rect, focus=None):
        # Cache a larger map for follow mode. Scroll by blitting only the visible region.
        size = rect[2:] if focus is None else (1380,1080)
        key = track.layout.title, size
        if key not in self.cache:
            surface = pg.Surface(size)
            cam = Camera.for_track(track, size)
            surface.fill(CARD)
            for x in range(0, size[0], 24):
                for y in range(0, size[1], 24):
                    pg.draw.circle(surface, EDGE, (x, y), 1)
            for i, poly in enumerate((track.outer_vertices, *track.inner_polygons)):
                pts = list(map(cam.point, poly))
                pg.draw.polygon(surface, "#3a4961" if not i else CARD, pts)
                pg.draw.lines(surface, "#8fa4bc", True, pts, 2)
            path = track.layout.centerline
            for i in range(0, len(path)-6, 14):
                pg.draw.line(surface, "#7789a1", cam.point(path[i]), cam.point(path[i+6]), 1)
            for i in range(20, len(path)-5, len(path)//7):
                p = pg.Vector2(cam.point(path[i]))
                d = (pg.Vector2(cam.point(path[i+5])) - p).normalize()
                n = d.rotate(90)
                pg.draw.lines(surface, "#c3cfdf", False, [p-4*d+4*n, p+2*d, p-4*d-4*n], 2)
            a,b = map(cam.point, track.finish_line)
            pg.draw.line(surface, WHITE, a,b,5)
            for i in range(0,10,2):
                pg.draw.line(surface, BG, pg.Vector2(a).lerp(b,i/10),
                             pg.Vector2(a).lerp(b,(i+1)/10), 4)
            self.cache[key] = surface, cam
        surface, cam = self.cache[key]
        view = self.screen.subsurface(rect)
        if focus is None:
            view.blit(surface, (0,0))
        else:
            ahead = pg.Vector2(min(105,focus.speed*.2),0).rotate(-focus.angle)
            center = pg.Vector2(focus.x,focus.y) + ahead
            x,y = cam.point(center)
            view.fill(CARD)
            view.blit(surface,(rect[2]//2-x,rect[3]//2-y))
            cam = Camera(center, rect[2:], cam.zoom)
        return view, cam

    def car(self, view, cam, car, color, radius):
        p = pg.Vector2(cam.point((car.x, car.y)))
        d = pg.Vector2(1,0).rotate(-car.angle)
        n = d.rotate(90)
        half = car.physics.length*cam.zoom/2
        width = max(3,round(car.physics.width*cam.zoom/2))
        arm = max(0,half-width)
        pg.draw.circle(view, color, p, round(half+radius-9), 2)
        pg.draw.line(view, color, p-d*arm, p+d*arm, 2*width)
        for tip in (p-d*arm, p+d*arm):
            pg.draw.circle(view, color, tip, width)
        for pos in (.32,-.43):
            mid = p+d*pos*half
            pg.draw.line(view, BG, mid-n*width*.7, mid+n*width*.7, max(2,width//2))
        nose = p+d*(half+2)
        pg.draw.polygon(view, WHITE, [nose+d*6,nose+n*4,nose-n*4])

    def header(self, title):
        self.text("RECORD", 40, 20, 21, WHITE, True)
        self.text("RUSH", 135, 20, 21, LIME, True)
        self.text(title.upper(), 230, 23, 16, GREY, True)
        if self.page=="editor" and self.editor.review:
            self.button("Last race analysis","review",481,12,202)
            self.text(f"${self.c.cash}",884,21,18,GOLD,True,True)
        elif self.page == "race":
            self.button("C   Full track" if self.follow else "C   Follow car","camera",704,12,184)
        elif self.page in ("home","shop","confirm","results","help","editor"):
            self.text(f"${self.c.cash}   /   {self.c.rounds} rounds", 884, 21, 18, GOLD, True, True)
        self.button("M   Sound " + ("off" if self.muted() else "on"), "mute", 904, 12, 156)

    def home(self):
        self.header("Career")
        self.box((40,86,1020,324))
        if not hasattr(self, "courses"):
            self.courses = [equipment(("stock","stock",h))[0] for h in (False,True)]
        track = self.courses[self.c.hard]
        view,cam = self.road(track, (630,95,415,300))
        editor.paint(view,cam,track,self.c.patches)
        self.text("923    /    " + track.layout.title.upper(), 72, 109, 16, BLUE, True)
        self.text("Hold the line.", 69, 131, 54, WHITE, True)
        self.text("Set a lap. Release a learning rival. Stay ahead for 60s.",72,215,19)
        self.text("Practice as long as you like. Wall rebounds count.",72,250,18,GREY)
        self.text(self.gear_names(),72,284,16,BLUE,True)
        self.button("Continue" if self.c.rounds else "Start practice", "start",72,322,190,True,True)
        self.button("Garage", "shop",276,322,132)
        self.button("How to play", "help",422,322,162)
        for i,name in enumerate(NAMES):
            x = 40+i*259
            self.box((x,430,243,185))
            self.text(name, x+14,444,24,(LIME,BLUE,GOLD,"#deafff")[i],True)
            self.text(f"${i+1}/sec",x+228,452,16,GREY,True,True)
            self.text(("Brakes early","Prefers clean lines","Uses wall rebounds",
                       "Boss   /   Sees every edit")[i], x+14,482,16)
            self.text(("250 ms   /   10 decisions/s","150 ms   /   20 decisions/s",
                       "100 ms   /   30 decisions/s","Instant   /   60 decisions/s")[i],x+14,507,15,GREY)
            open_ = i <= self.c.unlocked
            label = f"Race   /   {self.c.wins[i]} wins" if open_ else "Beat " + NAMES[i-1]
            self.button(label,"race"+str(i),x+14,550,215,open_)
        self.button("Track editor","editor",496,630,190,True,True)
        self.text("Setup best   " + seconds(self.c.records.get(self.c.key)),40,643,18,GREY)
        self.button("Test settings", "tune",702,630,186)
        self.button("Fresh start", "confirm",904,630,156)


    @staticmethod
    def draw_surfaces(view,cam,track):
        editor.paint(view,cam,track,getattr(track,"patches",()))

    def race(self):
        r = self.r
        track = r.world[0]
        testing = isinstance(r, tuning.TestDrive)
        trial = isinstance(r,tuning.TimeTrial)
        self.header("AI test   /   "+r.label if trial else "Solo test   /   "+track.layout.title if testing else "923   /   "+track.layout.title)
        car = r.bot.car if r.watching else r.player.car
        view, cam = self.road(track, (40,82,690,540), car if self.follow else None)
        focus = r.bot if r.watching else r.player
        if focus.wall.solids:
            editor.paint(view,cam,track,[p for p in focus.wall.patches if p[0] in editor.TOOLS])
            for obj in focus.wall.solids:
                editor.paint_object(view,cam,obj.display())
        else:
            self.draw_surfaces(view,cam,track)
        if not testing and not trial and r.phase=="defend":
            self.button("L   Lines "+("on" if self.live_lines else "off"),"lines",495,12,184)
            if self.live_lines:
                analysis_view.lines(view,cam,r.traces,False)
                for v,color in ((r.player,LIME),(r.bot,GOLD)):
                    path = [cam.point(p) for p in v.trace.points[-90:]]
                    if len(path)>1 and not (r.watching and v is r.player):
                        pg.draw.lines(view,color,False,path,2)
        gate = track.checkpoints[car.next_checkpoint]
        pg.draw.line(view, GOLD if r.watching else LIME, *map(cam.point,gate), 3)
        if r.phase != "practice":
            self.car(view, cam, r.bot.car, GOLD, 18)
        if not r.watching:
            self.car(view, cam, car, LIME, 13)
        self.box((746,82,314,540))
        if trial:
            test_menu.hud(self,r)
            return
        if testing:
            self.test_panel(r)
            return
        x = 766
        title = "Watching" if r.watching and r.phase=="defend" else PHASE[r.phase]
        self.text(title.upper(),x,98,21,LIME if r.phase in ("practice","defend") else GOLD,True)
        self.text(f"{r.left/60:05.2f}",x-2,123,48,WHITE,True)
        self.text(f"+${r.earned}",1038,146,22,GOLD,True,True)
        self.box((x,196,272,6),EDGE)
        self.box((x,196,round(272*r.left/DURATION),6),LIME)
        for i,(label,value,color) in enumerate((("You",r.best,LIME),(NAMES[r.level],r.target,GOLD),
                                             ("Current lap",r.bot.ticks if r.watching else r.player.ticks,WHITE))):
            self.text(label,x,219+i*35,18,color,True)
            self.text(seconds(value),1038,219+i*35,18,color,True,True)
        if r.target:
            gap = r.target-r.best
            self.text(("Lead  " if gap>=0 else "Behind  ")+seconds(abs(gap)),x,330,18,BLUE,True)
        else:
            self.text(f"Gate {car.next_checkpoint+1} / 14",x,330,18,BLUE,True)
        self.text(car.speed_label(),1038,330,17,GREY,False,True)
        if r.phase == "practice":
            lines = ["Follow the green gates.", "Set a lap to release the rival.", "Your car keeps moving."]
            self.button("Space   Release AI","release",x,550,274,bool(r.best),True)
        elif r.phase == "defend":
            lines = [f"Rival lap {r.bot.car.laps+1}   /   {r.changes} changes",
                     "Search offline" if r.error else f"Edits seen   {len(r.seen)} / {len(r.patches)}",
                     "Watch until Last Chance." if not r.watching else "Your best time is still in play."]
            if not r.watching:
                self.button("Tab   Watch rival","watch",x,550,274)
        elif r.phase == "ready":
            lines = ["Record beaten. Clock frozen.", "One warm-up, two timed laps.", "Beat the orange time."]
            self.button("Space   Start warm-up","watch",x,550,274,True,True)
        elif r.phase == "warmup":
            lines = ["This lap is untimed.", "Build speed before the line.", "Two chances follow."]
        else:
            lines = ["Beat the frozen orange time.",f"{r.tries} attempts left, including this lap.",
                     "R forfeits this attempt."]
        for i,line in enumerate(lines):
            self.text(line,x,390+i*33,16,GREY)
        reset = "R   Forfeit lap" if r.phase == "comeback" else "R   Reset lap"
        hint = "Esc   Pause" if r.watching else f"WASD / arrows   Drive      {reset}      Esc   Pause"
        if car.physics.reverse_speed and not r.watching:
            hint = f"Hold S / Down   Reverse after stopping      {reset}      Esc   Pause"
        self.text(hint,40,644,17,GREY)
        self.text("Green   You      Orange   Rival",1060,644,17,WHITE,True,True)

    def test_panel(self, r):
        v = r.player
        self.text("SOLO TEST",766,100,21,BLUE,True)
        self.text(seconds(v.ticks),766,130,40,WHITE,True)
        rows = (("Speed", v.car.speed_label()),
                ("Next gate", f"{v.car.next_checkpoint+1} / 14"),
                ("Last lap",seconds(v.last)), ("Best this test",seconds(r.best)),
                ("Prior test best",seconds(getattr(self,"previous",None))))
        for i,(label,value) in enumerate(rows):
            self.text(label,766,212+i*42,17,GREY)
            self.text(value,1038,212+i*42,17,LIME if i==3 else WHITE,True,True)
        self.text("Hold S / Down to reverse." if v.car.physics.reverse_speed else "Career upgrades are off.",766,448,17,BLUE)
        self.text("Editing starts a new test.",766,478,17,GREY)
        self.button("T   Edit settings","tune",766,550,274,True,True)
        self.text("WASD / arrows   Drive      R   Reset lap      C   Camera      Esc   Pause",40,644,17,GREY)

    def slider(self, pos, pressed=False):
        if self.page != "tune":
            return
        x,y = pos
        if pressed:
            self.drag = None
            for i,k in enumerate(tuning.TABS[self.tab]):
                if 587 <= x <= 817 and abs(y-(207+i*57)) <= 20:
                    self.drag = k
        if self.drag:
            _,lo,hi,*_ = tuning.FIELDS[self.drag]
            self.settings[self.drag] = tuning.adjust(self.drag,lo+(hi-lo)*(x-592)/220)

    def tune(self):
        self.header("Test settings   /   "+test_menu.label(self))
        self.button("Free garage","testshop",40,59,164)
        self.button("Track editor","testeditor",214,59,167)
        self.button("Switch layout","testlayout",391,59,176)
        self.text(f"{self.test_course.title}   /   {len(self.test_course.patches)} edits   /   Free testing",590,70,18,BLUE,True)
        self.button("Car handling","handling",40,116,164,True,self.tab==0)
        self.button("Steering","steering",214,116,133,True,self.tab==2)
        self.button("Body & collisions","body",357,116,202,True,self.tab==1)
        self.button("Save as…","naming",584,116,133)
        self.button("Presets","presets",727,116,119)
        self.button("Compare results","history",856,116,204)
        for i,k in enumerate(tuning.TABS[self.tab]):
            name,lo,hi,step,unit,hint = tuning.FIELDS[k]
            val = self.settings[k]
            y = 183 + i*57
            self.box((40,y,1020,50),CARD,8)
            self.text(name,56,y+11,17,WHITE,True)
            self.text(hint,224,y+12,16,GREY)
            self.button("−","minus "+k,524,y+1,48)
            self.button("+","plus "+k,832,y+1,48)
            self.box((592,y+21,220,6),EDGE)
            width = round(220*(val-lo)/(hi-lo))
            self.box((592,y+21,width,6),BLUE)
            stock = round(220*(tuning.DEFAULTS[k]-lo)/(hi-lo))
            self.box((591+stock,y+14,2,20),WHITE)
            pg.draw.circle(self.screen,LIME,(592+width,y+24),7)
            value = "Off" if not val and k in ("slow_turn_limit","steering_response","reverse_speed") else f"{val:g} {unit}"
            self.text(value,1036,y+11,17,LIME,True,True)
        if self.tab == 0:
            self.text("Reverse is free in tests. Set a speed above zero, then hold S or Down through a stop.",48,546,17,BLUE)
        if self.tab == 2:
            self.text("Try 120°/s, 0.20 s response and 450 px/s full steering. Release the key to straighten immediately.",48,486,17,BLUE)
            self.text("The cap fades over the last quarter of the speed range. Cut and cap end by top speed.",48,523,17,GREY)
        self.button("Back to career","home",40,614,198)
        self.button("Reset all tabs","defaults",254,614,207)
        self.button("Enter   Solo drive","test",592,614,206)
        self.button("Race AI","choose",820,614,240,True,True)

    def gear_names(self):
        car, wall = self.c.equipped
        return f"{CARS[car].name} car   /   {WALLS[wall].name} walls" + ("   /   Reverse" if self.c.reverse_on else "")

    def shop(self):
        test = self.page=="testshop"
        self.header("Free test garage" if test else "Garage")
        slot = self.test_slot if test else self.shop_tab
        tabs = ("Cars","Collisions","Reverse") if test else ("Cars","Collisions","Track","Reverse")
        for i,label in enumerate(tabs):
            self.button(label, ("testslot " if test else "shelf ")+str(i),40+149*i,80,139,True,slot==i)
        if test:
            self.text("Free to try. Both drivers use the same setup.",510,92,17,GREY)
            if slot < 2:
                active = tuning.garage_key(self.settings,slot)
        else:
            self.text("Buy once. Both drivers use your setup.",650,92,17,GREY)
        if slot == len(tabs)-1:
            enabled = bool(self.settings["reverse_speed"]) if test else self.c.reverse_on
            owned = test or self.c.reverse_owned
            self.box((40,160,1020,323))
            self.text("Reverse gear",66,185,30,WHITE,True)
            self.text("Hold S or Down to brake. After a quarter-second at rest, keep holding to back up.",66,250,19,GREY)
            self.text("Press W or Up to brake while reversing, then drive forward. Rivals can back out when stuck.",66,294,18,GREY)
            self.text("Change the speed in Test settings → Car handling." if test else "Works with every car. Reverse speed is limited to 150 px/s.",66,341,18,BLUE)
            label = ("Turn off" if enabled else "Turn on") if owned else f"Buy & enable   ${REVERSE_PRICE}"
            self.button(label,"reverse",66,404,232,owned or self.c.cash>=REVERSE_PRICE,True)
            status = "On" if enabled else "Off" if owned else f"Need ${max(0,REVERSE_PRICE-self.c.cash)} more" if self.c.cash<REVERSE_PRICE else "Available"
            self.text(status,321,414,19,LIME if enabled else GREY,True)
        elif slot == 2:
            self.box((40,160,1020,220))
            self.text("The Pinch",66,185,28,WHITE,True)
            self.text("A narrower road and a tighter bend. Switch back to Classic anytime.",66,240,19,GREY)
            label = ("Use Classic" if self.c.hard else "Use The Pinch") if self.c.pinch else f"Buy & use   ${TRACK_PRICE}"
            self.button(label,"layout",66,300,248,self.c.pinch or self.c.cash>=TRACK_PRICE,True)
        else:
            for index,(key,item) in enumerate(CATALOGS[slot].items()):
                x, y = 40+344*(index%3), 148+149*(index//3)
                selected = (active if test else self.c.equipped[slot])==key
                owned = test or key=="stock" or key in self.c.garage[slot]
                affordable = owned or self.c.cash>=item.price
                self.box((x,y,332,138), "#213530" if selected else CARD)
                self.text(item.name,x+15,y+9,21,LIME if selected else WHITE,True)
                self.text(item.description,x+15,y+43,15,GREY)
                label = "Equipped" if selected else "Equip" if owned else f"Buy & equip   ${item.price}"
                self.button(label,("testpart" if test else "equip")+f" {slot} {key}",x+14,y+76,190,affordable and not selected,not owned)
                if not affordable:
                    self.text(f"${item.price-self.c.cash} short",x+318,y+89,15,GOLD,True,True)
        if test:
            self.button("Test settings","tune",40,616,175)
            self.button("Track editor","testeditor",225,616,160)
            self.button("Race AI","choose",900,616,160,True,True)
            self.text(test_menu.parts(self.settings),410,628,17,BLUE,True)
            return
        self.button("Back to career","home",40,616,191)
        self.text(self.gear_names()+"   /   "+("The Pinch" if self.c.hard else "Classic"),1060,627,18,BLUE,True,True)

    def panel(self):
        self.header("Career")
        self.box((100,102,900,505))
        page, r = self.page, self.r
        if page == "results":
            title = "Record defended!" if r.won else "Record taken"
            summary = f"{NAMES[r.level]}   /   {(DURATION-r.left)/60:.2f}s defended   /   ${r.rate} per second"
            lines = [summary, f"You   {seconds(r.best)}       Rival   {seconds(r.target)}",
                     f"Time   +${r.earned}       Survival bonus   +${r.bonus}       Total   +${r.earned+r.bonus}"]
            if r.won and self.c.wins[r.level] == 1:
                lines.append(NAMES[r.level+1]+" unlocked!" if r.level<3 else "All four rivals defeated!")
            actions = [("Retry","start"),("Analysis","analysis"),("Garage","shop"),("Rivals","home")]
        elif page == "help":
            title = "Defend your fastest lap"
            lines = ["W / Up accelerates. S / Down brakes. Steer with A / D or the arrows.",
                     "Cross every highlighted gate in order. Walls count. Cars pass through each other.",
                     "Press Space to release the rival. Keep improving or press Tab to watch.",
                     "If beaten, finish your lap and take one more. Spectators get a warm-up and two tries.",
                     "The clock and earnings pause until you beat the target. Ties stay with the holder.",
                     "Survive 60 seconds to unlock the next rival and earn 30 extra seconds of pay.",
                     "L shows live lines. Use Analysis after a round to plan edits in the track editor."]
            actions = [("Career","home"),("Practice","start")]
        elif page == "pause" and isinstance(r, tuning.TimeTrial):
            title = "Test race paused"
            lines = ["Restart to reset both cars. Only finished races appear in results."]
            actions = [("Resume","resume"),("Restart","trial "+str(r.level)),("Edit settings","tune")]
        elif page == "pause" and isinstance(r, tuning.TestDrive):
            title = "Test paused"
            lines = ["Resume your lap or edit the settings to start another test."]
            actions = [("Resume","resume"),("Edit settings","tune"),("Career","home")]
        elif page == "confirm":
            title = "Start over?"
            lines = ["This clears money, purchases, wins, records and all rival memories.",
                     "Your current career cannot be restored after you confirm."]
            actions = [("Keep career","home"),("Erase career","reset")]
        else:
            title = "Paused"
            lines = ["Resume to continue. Leaving ends this attempt without a payout.",
                     "R resets your car and forfeits the current lap."]
            actions = [("Resume","resume"),("Leave round","home")]
        self.text(title,140,136,40,LIME,True)
        for i,line in enumerate(lines):
            self.text(line,140,222+42*i,18)
        for i,(label,action) in enumerate(actions):
            self.button(label,action,140+215*i,520,196,True,i==0)

    def draw(self):
        self.buttons.clear()
        self.screen.fill(BG)
        if self.page in ("editor","testeditor"):
            self.editor.draw(self)
        elif self.page=="testshop":
            self.shop()
        elif self.page in ("analysis","review"):
            analysis_view.report(self)
        elif self.page in ("naming","presets","history","overwrite","delete","comparison","choose"):
            test_menu.draw(self)
        else:
            {"home":self.home, "race":self.race, "shop":self.shop, "tune":self.tune}.get(self.page,self.panel)()
        if self.warning:
            self.text(self.warning,340,667,16,GOLD,True)


def main():
    pg.mixer.pre_init(44100,-16,2)
    pg.init()
    window = pg.display.set_mode(SIZE, pg.RESIZABLE)
    pg.display.set_caption("Record Rush V3.9   /   Circuit 923")
    clock = pg.time.Clock()
    with ProcessPoolExecutor(max_workers=1) as pool:
        game = Game(pool)
        running = True
        last = perf_counter()
        while running:
            now = perf_counter()
            dt, last = now-last, now
            rect = pg.Rect((0,0), SIZE).fit(window.get_rect())
            def logical(pos):
                return ((pos[0]-rect.x)*1100/max(1,rect.w), (pos[1]-rect.y)*700/max(1,rect.h))
            game.pointer = logical(pg.mouse.get_pos())
            old = game.page
            for e in pg.event.get():
                if e.type == pg.QUIT:
                    running = False
                elif e.type == pg.WINDOWFOCUSLOST and game.page=="race":
                    game.page = "pause"
                elif e.type == pg.KEYDOWN:
                    game.key(e.key)
                elif e.type == pg.TEXTINPUT and game.page=="naming":
                    game.draft = (game.draft+e.text)[:14]
                elif e.type == pg.MOUSEMOTION and game.drag and e.buttons[0]:
                    game.slider(logical(e.pos))
                elif e.type == pg.MOUSEBUTTONUP and e.button == 1:
                    game.drag = None
                elif (e.type == pg.MOUSEBUTTONDOWN and e.button in (1,3) and old==game.page and game.page in ("editor","testeditor")
                      and pg.Rect(editor.MAP).collidepoint(logical(e.pos))):
                    game.editor.click(logical(e.pos),e.button==3)
                elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1 and old == game.page:
                    game.slider(logical(e.pos), True)
                    for box,action in game.buttons:
                        if box.collidepoint(logical(e.pos)):
                            game.action(action)
                            break
            if old == game.page == "race":
                keys = pg.key.get_pressed()
                controls = ((keys[pg.K_w] or keys[pg.K_UP])-(keys[pg.K_s] or keys[pg.K_DOWN]),
                            (keys[pg.K_a] or keys[pg.K_LEFT])-(keys[pg.K_d] or keys[pg.K_RIGHT]))
                if game.r.phase=="defend":
                    game.frames.append(dt*1000)
                game.advance(dt, controls)
            game.draw()
            window.fill(BG)
            window.blit(game.screen if rect.size==SIZE else pg.transform.scale(game.screen,rect.size),rect)
            pg.display.flip()
            clock.tick(60)
        if game.r:
            game.r.close()
        if isinstance(game.r,Round) and not isinstance(game.r,tuning.TimeTrial):
            game.save()
    pg.quit()


if __name__ == "__main__":
    main()


