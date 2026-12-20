import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from game import Game, pg
from challenge import Career, Round
from configs import FIXED_DT
import tuning


class ReverseTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(tuning.DEFAULTS,reverse_speed=150)
        self.car = tuning.TestDrive(self.settings).player.car

    def test_brake_hold_and_steer(self):
        car = self.car
        car.speed = 10
        car.update(-1,0,FIXED_DT)
        self.assertGreater(car.speed,0)
        car.update(-1,0,FIXED_DT)
        self.assertEqual(car.speed,0)
        for _ in range(15):
            car.update(-1,0,FIXED_DT)
        self.assertEqual(car.speed,0)
        before = car.angle
        car.update(-1,1,FIXED_DT)
        self.assertLess(car.speed,0)
        self.assertLess(car.angle,before)
        for _ in range(90):
            car.update(-1,0,FIXED_DT)
        self.assertEqual(car.speed,-150)
        self.assertIn("REV",car.speed_label())
        car.update(0,0,FIXED_DT)
        self.assertGreater(car.speed,-150)
        for _ in range(40):
            car.update(1,0,FIXED_DT)
        self.assertGreater(car.speed,0)

    def test_reset_and_disabled(self):
        for car in (self.car,tuning.TestDrive(tuning.DEFAULTS).player.car):
            for _ in range(14):
                car.update(-1,0,FIXED_DT)
            car.update(0,0,FIXED_DT)
            for _ in range(14):
                car.update(-1,0,FIXED_DT)
            self.assertEqual(car.speed,0)
            car.reset(0,0,0)
            car.update(-1,0,FIXED_DT)
            self.assertEqual(car.speed,0)
        for _ in range(90):
            car.update(-1,0,FIXED_DT)
        self.assertEqual(car.speed,0)

    def test_reverse_crossing_and_rear_wall(self):
        v = tuning.TestDrive(self.settings).player
        c = v.car
        c.next_checkpoint = len(v.track.checkpoints)-1
        a = math.radians(c.angle)
        c.x += 8*math.cos(a)
        c.y -= 8*math.sin(a)
        for _ in range(45):
            v.move((-1,0))
        self.assertLess(c.speed,0)
        self.assertEqual(c.laps,0)
        self.assertEqual(c.next_checkpoint,len(v.track.checkpoints)-1)
        c.reset(*v.track.starting_position,v.track.starting_angle+90)
        for _ in range(100):
            v.move((-1,0))
        self.assertLess(math.dist(v.track.starting_position,(c.x,c.y)),v.track.layout.road_width/2)
        self.assertFalse(v.track.check_collision(c))

    def test_ownership(self):
        c = Career(cash=149)
        key=c.key
        self.assertFalse(c.toggle_reverse())
        self.assertEqual(c.cash,149)
        c.cash+=1
        self.assertTrue(c.toggle_reverse())
        self.assertNotEqual(c.key,key)
        self.assertEqual(c.cash,0)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"save.json"
            c.save(path)
            c=Career.read(path)
        r=Round(c,0)
        self.assertEqual(r.bot.car.physics.reverse_speed,150)
        self.assertEqual(r.player.car.physics,r.bot.car.physics)
        c.toggle_reverse()
        self.assertEqual(c.key,key)
        self.assertTrue(c.toggle_reverse())
        self.assertEqual(c.cash,0)

    def test_rival_escape(self):
        for level in range(4):
            r=Round(Career(reverse_owned=True,reverse_on=True),level)
            car=r.bot.car
            a,b=r.world[0].checkpoints[3]
            car.x,car.y=[(x+y)/2 for x,y in zip(a,b)]
            car.angle=math.degrees(math.atan2(car.y-a[1],a[0]-car.x))
            car.next_checkpoint=4
            car.speed=240
            r.best=1
            r.release()
            r.watch()
            backed=False
            for _ in range(1700):
                r.tick((0,0))
                backed |= car.speed<0
                if car.laps:
                    break
            self.assertTrue(backed and car.laps,level)

    def test_test_mode(self):
        pg.init()
        self.addCleanup(pg.quit)
        with patch.object(Career,"load",return_value=Career()),patch.object(Career,"save") as save:
            g=Game(None)
            g.action("tune")
            g.action("defaults")
            g.action("testshop")
            g.action("testslot 2")
            g.draw()
            g.action("reverse")
            g.action("testpart 0 jet")
            self.assertEqual(g.settings["reverse_speed"],150)
            with TemporaryDirectory() as folder:
                path=Path(folder)/"presets.json"
                tuning.Library(path).store("Back up",g.settings)
                values=tuning.Library(path).presets["Back up"]
                r=tuning.TimeTrial(values,3,None,"Back up")
                self.assertEqual(r.bot.car.physics.reverse_speed,150)
                self.assertEqual(r.summary()["settings"]["reverse_speed"],150)
            self.assertFalse(g.c.reverse_owned)
            save.assert_not_called()

