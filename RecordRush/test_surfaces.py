import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch
from concurrent.futures import ProcessPoolExecutor
from game import Game, pg
from challenge import Career,Round,Vehicle
from rivals import BASE, LineDriver, equipment, search
from editor import MAP
from surfaces import placement, TOOLS, points
from perception import PROFILES
from telemetry import compare
from tuning import TimeTrial, DEFAULTS


def gate(track,index):
    a,b = track.checkpoints[index]
    return tuple(round((x+y)/2) for x,y in zip(a,b))


class Workshop(unittest.TestCase):
    def setUp(self):
        self.c = Career(cash=500)
        self.t = equipment(self.c.setup)[0]
        self.ice = ("ice",*gate(self.t,4))

    def test_editor(self):
        pg.init()
        self.addCleanup(pg.quit)
        with patch.object(Career,"load",return_value=self.c),patch.object(Career,"save"):
            g=Game(None)
            g.action("editor")
            g.action("edit ice")
            g.action("edit ice")
            self.assertEqual(g.c.cash,425)
            x,y=g.editor.cam.point(self.ice[1:])
            g.editor.click((x+MAP[0],y+MAP[1]))
            self.assertEqual(points(g.editor.draft),2)
            g.action("edit clear")
            g.action("edit undo")
            g.draw()
            g.action("edit drive")
            self.assertEqual(len(g.r.patches),1)
            g.r.best=1
            g.action("release")
            g.key(pg.K_l)
            self.assertTrue(g.live_lines)
            g.draw()
            g.action("watch")
            for i in range(3600):
                g.step((0,0))
            self.assertEqual(g.page,"results")
            g.action("analysis")
            g.draw()
            g.action("editor")
            g.draw()
            self.assertTrue(g.editor.overlay)
            g.action("review")
            g.draw()
            g.key(pg.K_ESCAPE)
            self.assertEqual(g.page,"editor")
            g.editor.click((x+MAP[0],y+MAP[1]),True)
            self.assertFalse(g.editor.draft)
            g.action("home")
            self.assertTrue(g.c.patches)

    def test_placement(self):
        for k in TOOLS:
            result,_ = placement(self.t,k,self.t.starting_position,[])
            self.assertIsNone(result)
            self.assertIsNone(placement(self.t,k,self.t.finish_line[0],[])[0])
        self.assertIsNone(placement(self.t,"ice",(0,0),[])[0])
        items = []
        for n in range(4):
            p,_ = placement(self.t,"ice",gate(self.t,2*n+1),items)
            self.assertIsNotNone(p)
            items.append(p)
        self.assertIsNone(placement(self.t,"gravel",gate(self.t,10),items)[0])
        self.assertIsNone(placement(self.t,"boost",items[0][1:],items[:1])[0])
        self.assertEqual(points(items),8)
        self.assertIsNotNone(placement(self.t,"bounce",self.t.checkpoints[3][0],[])[0])

    def test_sight(self):
        self.c.buy_tool("ice")
        self.c.apply_edits([self.ice])
        pool=Mock()
        pool.submit.return_value.done.return_value=False
        r=Round(self.c,0,pool)
        r.tick((0,0))
        pool.submit.assert_not_called()
        r.best=1
        r.release()
        self.assertEqual(pool.submit.call_args.args[5],())
        r.watch()
        for _ in range(100):
            r.tick((0,0))
        self.assertFalse(r.seen)
        for _ in range(1200):
            r.tick((0,0))
        self.assertIn(self.ice,r.seen)
        pool.submit.return_value.done.return_value=True
        pool.submit.return_value.result.return_value=(BASE[0],1.)
        r.change_line()
        self.assertIn(self.ice,pool.submit.call_args.args[5])
        r.close()
        self.assertTrue(Round(self.c,0).seen)
        self.assertFalse(Round(self.c,1).seen)
        self.assertTrue(Round(self.c,3).seen)
        old_key=self.c.key
        self.c.apply_edits([("ice",*gate(self.t,3))])
        self.assertNotEqual(self.c.key,old_key)
        self.assertFalse(Round(self.c,0).seen)
        self.c.pinch=True
        self.c.toggle_track()
        self.assertFalse(self.c.patches)
        self.c.toggle_track()
        with TemporaryDirectory() as directory:
            path=Path(directory)/"c.json"
            self.c.save(path)
            self.assertEqual(Career.read(path),self.c)

    def test_decision_rates(self):
        for level in range(4):
            r=Round(self.c,level)
            driver=Mock(return_value=(.75,.3156))
            r.reaction.driver=driver
            delay,period,*_=PROFILES[level]
            for i in range(60):
                r.tick((0,0))
            driver.assert_not_called()
            r.best=1
            r.release()
            for _ in range(60):
                r.tick((0,0))
            self.assertEqual(driver.call_count,len(range(0,60,period))-sum(i<delay for i in range(0,60,period)))
            if level==3:
                self.assertEqual(r.bot.car.controls,(.75,.3156))
        self.assertIsNone(TimeTrial(DEFAULTS,0,None,"Stock").reaction)
        Round(self.c,2).finish(True)
        self.assertEqual(self.c.unlocked,3)

    def test_surfaces(self):
        def move(kind):
            self.t.patches=((kind,*self.t.starting_position),)
            v=Vehicle(self.t, self.physics, self.walls)
            v.car.speed=300
            v.move((1,1))
            return v.car.speed,v.car.angle
        _,self.physics,self.walls=equipment(self.c.setup)
        self.assertGreater(move("boost")[0],move("ice")[0])
        self.assertLess(move("gravel")[0],move("ice")[0])
        self.assertLess(move("ice")[1],move("boost")[1])
        def impact(kind):
            t,p,w=equipment(self.c.setup)
            target=t.checkpoints[4][0]
            t.patches=((kind,*target),)
            v=Vehicle(t,p,w)
            v.car.x,v.car.y = gate(t,4)
            v.car.angle = -pg.Vector2(target[0]-v.car.x,target[1]-v.car.y).as_polar()[1]
            v.car.speed=450
            for _ in range(20):
                v.move((0,0))
                if v.wall.clear_ticks==0:
                    return v.car.speed+v.wall.slip.length()
            self.fail("No contact")
        self.assertGreater(impact("bounce"),impact("sticky"))

    def test_analysis(self):
        r=Round(self.c,1)
        d=LineDriver(self.t.layout,BASE[1])
        for _ in range(800):
            r.tick(d(None,r.player.car))
            if r.best:
                break
        self.assertEqual(sum(r.traces[0]["sectors"]),r.best)
        self.assertEqual(len(compare(r.traces[0],r.traces[0])),14)

    def test_worker(self):
        with ProcessPoolExecutor(max_workers=1) as pool:
            params,style=pool.submit(search,self.c.setup,2,BASE[2],42,(self.ice,),1.).result(timeout=30)
            self.assertEqual(len(params),6)
            self.assertTrue(0<=style<=1.25)

