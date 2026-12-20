import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import tempfile
import unittest
from pathlib import Path
from itertools import product
from concurrent.futures import Future, ProcessPoolExecutor
from unittest.mock import Mock, patch

from game import Game, pg
from challenge import Career, Round, Vehicle, DURATION
from rivals import BASE, equipment, LineDriver, search
from preview import preview
import tuning


class GameTests(unittest.TestCase):
    def test_setting_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.json"
            self.assertEqual(tuning.load_settings(path), tuning.DEFAULTS)
            for value in (-10000,10000):
                settings = {k:tuning.adjust(k,value) for k in tuning.DEFAULTS}
                tuning.save_settings(settings,path)
                self.assertEqual(tuning.load_settings(path),settings)
                drive = tuning.TestDrive(settings)
                for _ in range(240):
                    drive.tick((1,0))
            path.write_text("{")
            self.assertEqual(tuning.load_settings(path),tuning.DEFAULTS)

    @patch.object(tuning,"save_settings")
    @patch.object(tuning,"load_settings",side_effect=tuning.DEFAULTS.copy)
    @patch.object(Career,"load",return_value=Career(cash=75,garage=[["braker"],["polish"]],equipped=["braker","polish"],pinch=True,hard=True))
    def test_solo(self,*_):
        pg.init()
        g = Game(None)
        g.test_course = tuning.TestCourse()
        g.action("tune")
        g.draw()
        g.slider((812,207),True)
        self.assertEqual(g.settings["max_speed"],1000)
        g.action("defaults")
        g.action("plus acceleration")
        g.action("body")
        g.action("minus wall_friction")
        g.draw()
        g.key(pg.K_RETURN)
        r = g.r
        self.assertEqual(r.world[0].layout.title,"Classic")
        self.assertEqual(r.player.car.physics.brake_power,500)
        self.assertEqual(r.player.car.physics.acceleration,325)
        self.assertEqual(r.player.wall.physics.friction,.30)
        d = LineDriver(r.world[0].layout,BASE[1],r.world[1])
        for i in range(800):
            g.step(d(None,r.player.car))
            if i%100==0:
                g.key(pg.K_c)
                g.draw()
        self.assertIsNotNone(r.best)
        g.key(pg.K_SPACE)
        self.assertEqual(r.phase,"practice")
        g.key(pg.K_t)
        self.assertEqual(g.previous,r.best)
        self.assertEqual(g.c,Career(cash=75,garage=[["braker"],["polish"]],equipped=["braker","polish"],pinch=True,hard=True))
        g.action("home")
        g.start(0)
        self.assertEqual(g.r.player.car.physics.acceleration,300)
        self.assertEqual(g.r.player.car.physics.brake_power,625)
        g.r.best = 400
        g.key(pg.K_SPACE)
        g.key(pg.K_TAB)
        g.key(pg.K_c)
        g.draw()
        self.assertTrue(g.r.watching and g.follow)
        self.assertEqual(g.r.left,DURATION)
        pg.quit()

    @patch.object(Career,"load",return_value=Career())
    def test_render_rates(self,*_):
        pg.init()
        g = Game(None)
        g.start(2)
        player = g.r.player
        driver = LineDriver(g.r.world[0].layout, BASE[2])
        tape = []
        for _ in range(600):
            action = driver(None, player.car)
            tape.append(action)
            for _ in range(2):
                g.step(action)
        reference = (player.car.x,player.car.y,player.car.next_checkpoint,g.r.best)
        self.assertIsNotNone(g.r.best)
        for fps in (30,60):
            g.start(2)
            for action in tape:
                for _ in range(fps//30):
                    g.advance(1/fps,action)
            c = g.r.player.car
            self.assertEqual((c.x,c.y,c.next_checkpoint,g.r.best),reference)
        pg.quit()

    def test_skip_gate(self):
        v = Vehicle(*equipment(("stock","stock",False)))
        a,b = v.track.finish_line
        x,y = v.track.starting_position
        dx,dy = b[1]-a[1], a[0]-b[0]
        path = [(x-dx,y-dy),(x+dx,y+dy)]
        for points in (path,path[::-1]):
            self.assertFalse(v.car.check_checkpoint(v.track.checkpoints,points))
        self.assertEqual(v.car.laps,0)

    def start(self, watch=False, left=180):
        self.r = r = Round(Career(), 0)
        r.best = 600
        r.release()
        if watch:
            r.watch()
        r.left = left
        r.player.move = Mock(return_value=None)
        r.bot.move = Mock(return_value=530)
        r.tick((0,0))
        return r

    def test_spectator(self):
        r = self.start(True,181)
        self.assertEqual(r.phase,"ready")
        r.watch()
        r.player.move = Mock(side_effect=[400,530,529])
        for _ in range(3):
            r.tick((0,0))
            self.assertEqual((r.left,r.earned,r.target),(180,57,530))
        self.assertEqual((r.phase,r.best),("defend",529))
        r.bot.move.assert_called_once()
        r.bot.move.return_value = None
        r.player.move = Mock(return_value=None)
        for _ in range(180):
            r.tick((0,0))
        self.assertEqual((r.profile.cash,r.profile.unlocked),(90,1))

    def test_driving_loss(self):
        r = self.start()
        r.player.move.side_effect = [531,530]
        for _ in range(2):
            r.tick((0,0))
        self.assertEqual((r.phase,r.profile.cash,r.won),("results",57,False))
        r.finish(True)
        self.assertEqual(r.profile.cash,57)

    def test_deadline(self):
        r = self.start(False,1)
        self.assertEqual(r.phase,"comeback")
        r.player.move.return_value = 520
        r.tick((0,0))
        self.assertEqual((r.won,r.left,r.profile.cash),(True,0,90))

    def test_same_tick_tie(self):
        r = Round(Career(),0)
        r.release()
        self.assertEqual(r.phase,"practice")
        r.best = 620
        r.release()
        r.player.move = r.bot.move = Mock(return_value=512)
        r.tick((0,0))
        self.assertEqual(r.phase,"defend")

    def test_setup_matrix(self):
        for settings in product(("stock","braker"),("stock","polish"),(False,True)):
            t,p,w = equipment(settings)
            for params in BASE:
                self.assertIsNotNone(preview(t,LineDriver(t.layout,params,p),True,
                                             physics=p,collision=w,speed=0),settings)

    def test_overlap(self):
        world = equipment(("stock","stock",True))
        d = LineDriver(world[0].layout, BASE[2])
        def drive(count):
            cars = [Vehicle(*world) for _ in range(count)]
            traces = [[] for _ in cars]
            for _ in range(950):
                for v,trace in zip(cars,traces):
                    c = v.car
                    lap = v.move(d(None,c))
                    trace.append((c.x,c.y,c.angle,c.next_checkpoint,lap,v.wall.clear_ticks))
            return traces
        solo, = drive(1)
        self.assertTrue(any(t[-1]==0 for t in solo))
        self.assertTrue(any(t[-2] for t in solo))
        self.assertEqual(drive(2),[solo,solo])

    def test_save(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"c.json"
            c = Career(cash=200)
            for i in range(3):
                if i==2:
                    c.toggle_track()
                else:
                    c.equip(i,("braker","polish")[i])
                r = Round(c,i)
                r.left = 0
                r.finish(True)
                c.memory[str(i)] = list(BASE[i])
                r.record(600-i)
                c.save(path)
                self.assertEqual(Career.load(path),c)
            self.assertEqual((len(c.records),c.unlocked,c.cash),(3,3,555))
            path.write_text("{")
            self.assertEqual(Career.load(path),c)
            Career().save(path)
            self.assertEqual(Career.load(path),Career())

    def test_late(self):
        pool = Mock()
        future = Future()
        pool.submit.return_value = future
        r = Round(Career(),0,pool)
        r.best = 100
        r.release()
        r.bot.move = Mock(return_value=555)
        r.tick((0,0))
        self.assertEqual(r.late,1)
        future.set_result((266,*BASE[0][1:]))
        r.bot.move.return_value = None
        r.tick((0,0))
        self.assertEqual(r.changes,0)
        r.bot.move.return_value = 533
        r.tick((0,0))
        self.assertEqual(r.changes,1)

    def test_worker(self):
        with ProcessPoolExecutor(max_workers=1) as pool:
            for i in range(3):
                params = pool.submit(search,("stock","stock",False),i,BASE[i],42).result(timeout=30)
                self.assertNotEqual(params,BASE[i])

    @patch.object(Career,"save")
    @patch.object(Career,"load",return_value=Career())
    def test_controls(self,*_):
        pg.init()
        g = Game(None)
        g.draw()
        g.key(pg.K_RETURN)
        d = LineDriver(g.r.world[0].layout,BASE[1])
        for _ in range(900):
            g.step(d(None,g.r.player.car))
            if g.r.best:
                break
        self.assertIsNotNone(g.r.best)
        g.key(pg.K_SPACE)
        g.key(pg.K_TAB)
        g.draw()
        for _ in range(DURATION):
            g.step((0,0))
        g.draw()
        self.assertEqual((g.page,g.c.cash),("results",90))
        for a in ("shop","equip 0 braker","home","help","home","confirm","reset"):
            g.action(a)
            g.draw()
        self.assertEqual(g.c,Career())
        pg.quit()


if __name__ == "__main__":
    unittest.main()

