"""Test settings, preset management and race comparisons."""
import pygame as pg
import tuning
from rivals import NAMES
from garage import CATALOGS

WHITE, GREY, LIME, GOLD, BLUE = "#f3f7ff", "#adbed4", "#bbfa50", "#ffad62", "#66deff"


def time(ticks):
    return "—" if ticks is None else f"{ticks/60:.2f} s"


def parts(values):
    names = []
    for i,group in enumerate(CATALOGS):
        key = tuning.garage_key(values,i)
        names.append(group[key].name if key else "Custom")
    return f"Car   {names[0]}    /    Walls   {names[1]}" + (f"   /   REV {values['reverse_speed']:g}" if values.get("reverse_speed") else "")


def details(row):
    layout = "The Pinch" if row.get("hard") else "Classic"
    mode = "Instant" if row.get("instant",True) or row["rival"]=="Vector" else "Career"
    return f'{layout}   /   {len(row.get("patches",[]))} edits   /   {mode}'


def label(g):
    if g.selected in g.library.presets and g.library.presets[g.selected] == g.settings:
        return g.selected
    if g.settings == tuning.DEFAULTS:
        return "Stock"
    if g.selected:
        return g.selected + " *"
    return "Custom"


def action(g,a):
    lib = g.library
    if a in ("presets","history","choose","naming"):
        if a == "naming":
            g.draft = ""
        g.offset = 0
        g.page = a
    elif a == "savepreset":
        name = g.draft.strip()
        if not name:
            return
        g.pending = next((n for n in lib.presets if n.casefold()==name.casefold()),name)
        if g.pending in lib.presets:
            g.page = "overwrite"
        else:
            action(g,"store")
    elif a == "store":
        lib.store(g.pending,g.settings)
        g.selected = g.pending
        g.page = "tune"
        g.warning = ""
    elif a == "erase":
        lib.remove(g.pending)
        if g.pending == g.selected:
            g.selected = None
        g.offset = 0
        g.page = "presets"
        g.warning = ""
    elif a in ("next","prev"):
        g.offset = max(0,g.offset+(6 if a == "next" else -6))
    elif a.startswith(("load ","delete ","restore ")):
        op, index = a.split()
        if op == "restore":
            row = lib.history[int(index)]
            g.settings = row["settings"].copy()
            g.test_course.restore(row)
            g.selected = row["name"] if lib.presets.get(row["name"]) == g.settings else None
            g.page = "tune"
        else:
            name = list(lib.presets)[int(index)]
            if op=="delete":
                g.pending = name
                g.page = "delete"
            else:
                g.selected = name
                g.settings = lib.presets[name].copy()
                g.page = "tune"
    elif a.startswith("trial "):
        if g.r:
            g.r.close()
        g.r = tuning.TimeTrial(g.settings,int(a[-1]),g.pool,label(g),g.test_course)
        g.debt = 0
        g.page = "race"
        try:
            tuning.save_settings(g.settings)
            g.warning = ""
        except OSError:
            g.warning = "Could not save test settings."
    elif a == "launch":
        g.r.launch()
        g.play(0)


def draw(g):
    page,lib = g.page,g.library
    g.header("Testing   /   "+g.test_course.title)
    if page in ("naming","overwrite","delete"):
        g.box((90,145,920,375))
        title = {"naming":"Name this preset","overwrite":"Replace saved settings?",
                 "delete":"Delete this preset?"}[page]
        g.text(title,126,178,34,WHITE,True)
        g.text("Includes all car and wall settings. Previous results stay available.",126,242,18,GREY)
        g.box((126,290,840,60),"#0b101c")
        g.text(g.draft+"|" if page=="naming" else g.pending,146,300,24,LIME,True)
        g.button("Cancel","presets" if page=="delete" else "tune",126,410,184)
        name,op = {"naming":("Save preset","savepreset"),"overwrite":("Replace","store"),
                   "delete":("Delete","erase")}[page]
        g.button(name,op,736,410,230,page!="naming" or bool(g.draft.strip()),True)
    elif page == "choose":
        g.text("Race a rival",40,78,34,WHITE,True)
        g.text(parts(g.settings),40,139,20,BLUE,True)
        g.text(f"{g.test_course.title}   /   {len(g.test_course.patches)} edits",1058,139,19,GREY,True,True)
        g.text("Both cars start together. Fastest lap in 60 seconds wins. Learning resets every run.",40,185,18)
        mode = "Instant" if g.test_course.instant else "Career"
        g.button("Reactions   /   "+mode,"testreaction",40,237,250,True,True)
        g.text("Click to switch. Vector always has instant control and full sight.",310,249,17,GREY)
        for i,name in enumerate(NAMES):
            x = 40+259*i
            g.box((x,320,243,177))
            g.text(("Early braking","Fast clean lines","Wall rebounds","Full track knowledge")[i],x+15,338,17,WHITE)
            rate = "Instant" if i==3 or g.test_course.instant else ("250 ms","150 ms","100 ms")[i]
            g.text(rate+"   /   "+("Full sight" if i==3 else "Limited sight"),x+15,374,16,GREY)
            g.button(name,"trial "+str(i),x+15,424,213,True,True)
        g.button("Edit settings","tune",40,574,175)
        g.button("Free garage","testshop",227,574,175)
        g.button("Track editor","testeditor",414,574,175)
        g.button("Compare results","history",830,574,230)
    elif page=="comparison":
        row = g.summary
        g.text("Fastest lap   /   "+tuning.gap(row),40,98,36,LIME,True)
        g.text(row["name"]+"    /    "+details(row),40,172,20,BLUE)
        for i,(who,best,laps) in enumerate((("You",row["you"],row["laps"]),
                                          (row["rival"],row["ai"],row["ai_laps"]))):
            x = 40+i*520
            g.box((x,235,500,180))
            g.text(who,x+26,252,23,GOLD if i else LIME,True)
            g.text(time(best) if best else "No valid lap",x+26,295,35,WHITE,True)
            g.text(f"{laps} laps completed    /    {row['object_hits'][i]} obstacle hits",x+26,360,18,GREY)
        g.text("Search offline" if row["error"] else f'Rival strategy changes   {row["changes"]}',40,447,18,GREY)
        g.button("Retry","trial "+str(NAMES.index(row["rival"])),40,570,184,True,True)
        g.button("Change rival","choose",240,570,197)
        g.button("Edit settings","tune",454,570,190)
        g.button("Compare results","history",660,570,226)
        g.button("Career","home",902,570,158)
    else:
        history = page=="history"
        rows = lib.history if history else list(lib.presets)
        g.text("Race results" if history else "Saved presets",40,76,32,WHITE,True)
        g.text("Load restores the exact settings from that run. Times are best laps." if history else
               "Load a setup to edit it, drive solo or race a rival.",40,132,17,GREY)
        if not rows:
            g.text("Finish a test race to see results here." if history else "No presets saved yet.",40,235,22,BLUE)
        if history and rows:
            for x,title in zip((52,252,479,595,702,805),("Date","Setup","Rival","You","AI","Gap")):
                g.text(title,x,170,16,GREY,True)
        for i in range(g.offset,min(len(rows),g.offset+6)):
            y = 200+64*(i-g.offset)
            g.box((40,y,1020,57))
            if history:
                r = rows[i]
                for x,s in zip((52,252,479,595,702,805),(r["date"],r["name"],r["rival"],time(r["you"]),time(r["ai"]),tuning.gap(r))):
                    g.text(s,x,y+5,15,WHITE)
                g.text(details(r)+"     /     "+parts(r["settings"]),52,y+29,14,GREY)
                g.button("Load",f"restore {i}",961,y+4,89)
            else:
                name = rows[i]
                v = lib.presets[name]
                g.text(name,56,y+13,19,LIME,True)
                g.text(f'Speed {v["max_speed"]}    Brakes {v["brake_power"]}    Bounce {v["wall_restitution"]:g}',390,y+16,16,GREY)
                g.button("Load",f"load {i}",800,y+4,115)
                g.button("Delete",f"delete {i}",928,y+4,120)
        g.button("Settings","tune",40,610,166)
        g.button("Race AI" if history else "Save current as…","choose" if history else "naming",222,610,228)
        g.button("Previous","prev",685,610,170,g.offset>0)
        g.button("Next","next",870,610,190,g.offset+6<len(rows))
    if lib.invalid:
        g.text("Cannot read test-library.json. Saving is disabled to protect your data.",40,664,15,GOLD)


def hud(g,r):
    g.text(NAMES[r.level]+"   /   TEST",766,98,21,BLUE,True)
    g.text(time(r.left),766,135,39,WHITE,True)
    for i,(title,value,color) in enumerate((("Your best",time(r.best),LIME),
            ("Rival best",time(r.target),GOLD),("Your lap",time(r.player.ticks),WHITE),
            ("Laps   You / AI",f"{r.player.car.laps} / {r.bot.car.laps}",WHITE))):
        g.text(title,766,215+39*i,18,color)
        g.text(value,1038,215+39*i,18,color,True,True)
    grid = r.phase=="grid"
    g.text("Both cars start together." if grid else tuning.gap({"you":r.best,"ai":r.target}),766,390,18,BLUE,True)
    g.text("Fastest valid lap wins." if grid else "Speed   "+r.player.car.speed_label(),766,434,17)
    g.text("AI search offline" if r.error else f"{r.world[0].layout.title}   /   {len(r.patches)} edits",766,474,16,GREY)
    g.button("Space   Start race" if grid else "T   Edit settings","launch" if grid else "tune",766,550,274,True,True)
    g.text("WASD / arrows   Drive      C   Camera      T   Settings      Esc   Pause",40,644,17,GREY)

