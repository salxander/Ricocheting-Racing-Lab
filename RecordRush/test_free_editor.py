import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from game import Game, pg, Career
from rivals import NAMES, BASE, LineDriver
from garage import CATALOGS
from surfaces import TOOLS, points
from editor import MAP
import tuning


class FreeEditorTests(unittest.TestCase):
    def setUp(self):
        pg.init()
        self.addCleanup(pg.quit)
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.c = Career(cash=0,tools=["gravel"],edits=[[["gravel",100,200]],[]])
        self.original = deepcopy(self.c)
        with patch.object(Career,"load",return_value=self.c):
            self.g = Game(None)
        self.g.library=tuning.Library(self.root/"library.json")
        self.g.test_course=tuning.TestCourse()
        self.g.action("tune")
        self.g.action("defaults")
        real_save = tuning.save_settings
        def temporary(data,path=tuning.FILE):
            real_save(data,self.root/path.name)
        stub=patch.object(tuning,"save_settings",side_effect=temporary)
        stub.start()
        self.addCleanup(stub.stop)
        lock=patch.object(Career,"save",side_effect=AssertionError("Career write"))
        lock.start()
        self.addCleanup(lock.stop)

    def tearDown(self):
        self.assertEqual(self.g.c,self.original)

    def edit(self):
        g=self.g
        g.action("testlayout")
        g.action("testeditor")
        ed=g.editor
        self.assertFalse(ed.draft)
        for i,kind in enumerate(TOOLS):
            g.action("edit "+kind)
            a,b=ed.track.checkpoints[1+i*2]
            p = a if TOOLS[kind].wall else ((a[0]+b[0])/2,(a[1]+b[1])/2)
            x,y=ed.cam.point(p)
            ed.click((MAP[0]+x,MAP[1]+y))
        self.assertEqual(points(ed.draft),9)
        g.draw()
        g.action("edit drive")
        self.assertEqual(g.page,"choose")

    def test_all_free_parts_and_tracks(self):
        g=self.g
        g.action("testshop")
        for slot,items in enumerate(CATALOGS):
            g.action(f"testslot {slot}")
            for key,item in items.items():
                g.action(f"testpart {slot} {key}")
                self.assertEqual(tuning.garage_key(g.settings,slot),key)
                g.draw()
        self.edit()
        g.action("tune")
        g.action("test")
        self.assertEqual(g.r.world[0].layout.title,"The Pinch")
        self.assertEqual(len(g.r.player.wall.patches),5)
        g.key(pg.K_t)
        g.action("testlayout")
        self.assertFalse(g.test_course.patches)
        g.action("testlayout")
        self.assertEqual(tuning.TestCourse.load(self.root/"test-tracks.json"),g.test_course)
        g.action("testeditor")
        g.action("edit clear")
        g.key(pg.K_ESCAPE)
        self.assertEqual(len(g.test_course.patches),5)

    def test_races_and_history(self):
        g=self.g
        g.action("testshop")
        g.action("testpart 0 compact")
        g.action("testpart 1 soft")
        self.edit()
        for instant in (True,False):
            if instant!=g.test_course.instant:
                g.action("testreaction")
            for i in range(4):
                g.action("choose")
                g.draw()
                g.action(f"trial {i}")
                r=g.r
                g.key(pg.K_SPACE)
                self.assertEqual(bool(r.reaction.delay),not instant and i<3)
                self.assertEqual(len(r.seen),5 if i==3 else 0)
                self.assertEqual(r.bot.wall.patches,r.player.wall.patches)
                self.assertEqual(r.bot.car.physics,CATALOGS[0]["compact"].physics)
                driver = LineDriver(r.world[0].layout,BASE[1],r.world[1])
                for tick in range(3600):
                    g.step(driver(None,r.player.car))
                self.assertEqual(g.page,"comparison")
                self.assertEqual(g.summary["rival"],NAMES[i])
                self.assertTrue(r.best and r.target)
                self.assertEqual(len(r.seen),5)
                g.draw()
        saved=g.test_course.snapshot()
        g.action("history")
        g.draw()
        g.test_course=tuning.TestCourse()
        g.action("restore 1")
        self.assertEqual(g.test_course.snapshot(),saved)
        self.assertEqual(len(tuning.Library(self.root/"library.json").history),8)

    def test_vector_preview(self):
        self.edit()
        with ProcessPoolExecutor(max_workers=1) as pool:
            r=tuning.TimeTrial(self.g.settings,3,pool,"Test",self.g.test_course)
            r.launch()
            params,style=r.future.result(timeout=30)
            self.assertEqual(len(params),6)
            r.close()

