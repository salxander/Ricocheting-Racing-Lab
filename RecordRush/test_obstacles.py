import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import unittest
from unittest.mock import patch
from pygame import Vector2
from challenge import Vehicle, Career, Round
from check_obstacles import scenario
from rivals import equipment, BASE, search, LineDriver, Reaction, preview
from surfaces import placement, points, CATALOG
from obstacles import cost, ITEMS
from game import Game, pg
from editor import MAP
from tuning import TestCourse


class ObstacleTests(unittest.TestCase):
    def setUp(self):
        self.c = Career(cash=500)
        self.t,self.p,self.w = equipment(self.c.setup)
        self.a,self.b = map(Vector2,self.t.checkpoints[4])

    def test_route_and_budget(self):
        a,b = self.a,self.b
        item = placement(self.t,"island",a.lerp(b,.3),[])[0]
        self.assertIn("blocked",placement(self.t,"island",a.lerp(b,.7),[item],unlimited=True)[1])
        self.assertIsNone(placement(self.t,"cone",item[1:3],[item])[0])
        self.assertIsNone(placement(self.t,"cone",self.t.starting_position,[])[0])
        edits = scenario(False,0)
        self.assertEqual((points(edits),cost(edits)),(0,6))
        self.assertIsNone(placement(self.t,"cone",(a+b)/2,edits)[0])
        self.assertIsNotNone(placement(self.t,"cone",(a+b)/2,edits,unlimited=True)[0])
        self.assertIsNotNone(placement(self.t,"ice",(a+b)/2,edits)[0])

    def test_impact_and_ghost_isolation(self):
        a,b = self.a,self.b
        for kind,spec in ITEMS.items():
            with self.subTest(kind=kind):
                item = placement(self.t,kind,(a+b)/2,[],angle=round((b-a).as_polar()[1]))[0]
                self.t.patches = [item]
                v,ghost = [Vehicle(self.t,self.p,self.w) for _ in range(2)]
                d = (b-a).normalize().rotate(90)
                origin = Vector2(item[1:3])
                v.car.x,v.car.y = origin-d*55
                v.car.angle = -d.as_polar()[1]
                v.car.speed = 600
                for _ in range(15):
                    v.move((0,0))
                self.assertGreater(v.object_hits,0)
                self.assertLess(v.car.speed,575)
                self.assertEqual(ghost.wall.solids[0].display(),item)
                if spec.mass:
                    self.assertGreater(origin.distance_to(v.wall.solids[0].display()[1:3]),20)
                else:
                    self.assertLess((Vector2(v.car.x,v.car.y)-origin).dot(d),0)
                v.wall.reset_objects()
                self.assertEqual(v.wall.solids[0].display(),item)

    def test_memory(self):
        self.c.tools = list(CATALOG)
        self.c.apply_edits(scenario(False,0))
        self.assertEqual(len(Round(self.c,3).seen),3)
        for level in range(3):
            r = Round(self.c,level)
            self.assertFalse(r.seen)
            r.best = 1
            r.release()
            r.watch()
            for _ in range(1500):
                r.tick((0,0))
                if len(r.seen)==3:
                    break
            r.close()
            self.assertEqual(Round(self.c,level).seen,set(self.c.patches))
        self.c.apply_edits(scenario(False,1))
        self.assertFalse(Round(self.c,1).seen)

    def test_route_search(self):
        known = scenario(False,0)
        self.t.patches = known
        self.t.layout.max_steps = 3600
        def score(params,tactic):
            driver = LineDriver(self.t.layout,params,self.p)
            driver.tactic = tactic
            return preview(self.t,Reaction(2,driver,known,known),True,physics=self.p,collision=self.w)
        winner = search(self.c.setup,2,BASE[2],42,known)
        self.assertLess(score(*winner)[0],score(BASE[2],1.)[0])

    def test_editor(self):
        pg.init()
        self.addCleanup(pg.quit)
        with patch.object(Career,"load",return_value=self.c), patch.object(Career,"save"), patch.object(TestCourse,"save"):
            g = Game(None)
            g.test_course = TestCourse()
            for mode in ("testeditor","editor"):
                g.action(mode)
                g.action("edit objects")
                g.action("edit barrier")
                g.key(pg.K_e)
                x,y = g.editor.cam.point((self.a+self.b)/2)
                g.editor.click((x+MAP[0],y+MAP[1]))
                self.assertEqual(g.editor.draft[0][3],15)
                g.draw()
                g.action("edit apply")
                if mode=="testeditor":
                    self.assertFalse(self.c.patches)
                    self.assertEqual(self.c.cash,500)
                    self.assertEqual(g.test_course.edits[0][0][3],15)
            self.assertEqual(self.c.cash,340)
            self.assertEqual(self.c.patches[0][3],15)

