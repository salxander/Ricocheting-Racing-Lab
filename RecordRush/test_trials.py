import os
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from game import Game, pg, Career
from rivals import LineDriver, BASE
import tuning
from tuning import save_settings as save_local


class TrialTests(unittest.TestCase):
    def setUp(self):
        pg.init()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"library.json"
        self.c = Career(cash=145,garage=[["braker"],["polish"]],equipped=["braker","polish"],pinch=True,hard=True,records={"111":452},
                        memory={"0":list(BASE[0])})
        self.original = deepcopy(self.c)
        with patch.object(Career,"load",return_value=self.c):
            self.g = Game(None)
        self.g.library = tuning.Library(self.path)
        self.g.test_course = tuning.TestCourse()
        self.g.action("tune")
        self.g.action("defaults")
        self.addCleanup(pg.quit)

    def test_slow_turns(self):
        from car import Car
        from math import radians
        for steering in (-1, 1):
            for speed, factor in [(50,.6), (100,.6), (200,.8), (300,1), (500,1)]:
                changes = []
                for percent in (0,40):
                    values = dict(tuning.DEFAULTS, steering=40, wheelbase=15, grip=3000,
                                  friction=0, slow_turn_reduction=percent)
                    physics = tuning.setup(values).car
                    car = Car(0,0,0,None,physics)
                    car.speed = speed
                    car.update(0,steering,1/60)
                    changes.append(car.angle)
                    self.assertAlmostEqual(speed / abs(radians(car.angle)*60),physics.turning_radius(speed))
                self.assertAlmostEqual(changes[1],changes[0]*factor)
        trial = tuning.TimeTrial(values,1,None,"Soft")
        self.assertEqual(trial.bot.car.physics.slow_turn_reduction,40)
        self.assertEqual(trial.player.car.physics.slow_turn_reduction,40)

    def test_steering_controls(self):
        from car import Car
        from math import radians
        g = self.g
        g.action("steering")
        for i in range(1,5):
            g.slider((812,207+57*i),True)
        self.assertEqual(g.settings["slow_turn_reduction"],95)
        g.settings.update(slow_turn_limit=120,steering_response=.2,full_steering_speed=450)
        g.draw()
        g.library.store("Soft",g.settings)
        saved = tuning.Library(self.path).presets["Soft"]
        self.assertEqual(saved,g.settings)
        trial = tuning.TimeTrial(saved,1,None,"Soft")
        p = trial.bot.car.physics
        self.assertEqual(p,trial.player.car.physics)
        for direction in (1,-1):
            car = Car(0,0,0,None,p)
            for step in range(1,13):
                car.update(1,direction,1/60)
                self.assertAlmostEqual(car.controls[1],direction*step/12)
            car.update(1,-direction,1/60)
            self.assertAlmostEqual(car.controls[1],-direction/12)
            car.update(1,0,1/60)
            self.assertEqual(car.controls[1],0)
            rate = direction*radians(500)
            self.assertAlmostEqual(p.steering_rate(300,rate),direction*radians(120))
            self.assertEqual(p.steering_rate(450,rate),rate)
            self.assertAlmostEqual(p.steering_factor(100),.05)
        self.assertTrue(0 < p.steering_factor(300) < 1)

    def test_legacy_steering(self):
        old = dict(tuning.DEFAULTS,steering=35)
        for key in ("slow_turn_reduction","slow_turn_limit","steering_response","full_steering_speed"):
            del old[key]
        tuning.save_settings(old,self.path)
        self.assertEqual(tuning.load_settings(self.path),dict(tuning.DEFAULTS,steering=35))
        row = dict(name="Old",rival="Apex",date="old",you=540,ai=550,laps=6,ai_laps=6,settings=old)
        tuning.save_settings(dict(presets={"Old":old},history=[row]),self.path)
        lib = tuning.Library(self.path)
        self.assertFalse(lib.invalid)
        self.assertEqual(lib.presets["Old"]["slow_turn_reduction"],0)
        self.assertEqual(lib.history[0]["settings"]["steering"],35)
        lib.store("Soft",dict(tuning.DEFAULTS,slow_turn_reduction=40))
        self.assertEqual(tuning.Library(self.path).presets["Soft"]["slow_turn_reduction"],40)

    def test_presets(self):
        g = self.g
        g.action("plus max_speed")
        g.action("minus wall_friction")
        g.action("naming")
        g.draft = "Slip"
        g.key(pg.K_RETURN)
        saved = g.settings.copy()
        g.action("defaults")
        g.action("presets")
        g.action("load 0")
        self.assertEqual(g.settings,saved)
        g.action("plus grip")
        g.action("naming")
        g.draft = "SLIP"
        g.key(pg.K_RETURN)
        self.assertEqual(g.page,"overwrite")
        self.assertEqual(tuning.Library(self.path).presets["Slip"],saved)
        g.action("store")
        self.assertEqual(tuning.Library(self.path).presets,{"Slip":g.settings})
        g.action("presets")
        g.action("delete 0")
        g.key(pg.K_ESCAPE)
        self.assertTrue(g.library.presets)
        g.action("delete 0")
        g.action("erase")
        self.assertFalse(tuning.Library(self.path).presets)

    @patch.object(tuning,"save_settings")
    @patch.object(Career,"save")
    def test_all_rivals(self,save,write):
        g = self.g
        def local(data,path=None):
            if path:
                return save_local(data,path)
        write.side_effect = local
        g.action("mute")
        g.action("plus brake_power")
        g.action("plus wall_restitution")
        g.library.store("Bounce",g.settings)
        g.action("load 0")
        for i in range(3):
            g.action("choose")
            g.draw()
            g.action("trial "+str(i))
            g.draw()
            r = g.r
            self.assertEqual(r.params,BASE[i])
            self.assertIs(r.player.car.physics,r.bot.car.physics)
            self.assertEqual(r.player.car.physics.brake_power,525)
            self.assertEqual(r.player.wall.physics.restitution,.30)
            self.assertIs(r.player.wall.physics,r.bot.wall.physics)
            self.assertEqual(r.world[0].layout.title,"Classic")
            g.step((1,1))
            self.assertEqual(r.left,3600)
            g.key(pg.K_SPACE)
            d = LineDriver(r.world[0].layout,BASE[1],r.world[1])
            for _ in range(3600):
                g.step(d(None,r.player.car))
            g.draw()
            self.assertEqual(g.page,"comparison")
            self.assertTrue(r.best and r.target)
            if i==1:
                self.assertEqual(r.best,r.target)
            self.assertEqual(g.c,self.original)
            print(i,r.best,r.target,r.player.car.laps,r.bot.car.laps)
        save.assert_not_called()
        g.library = tuning.Library(self.path)
        self.assertEqual(len(g.library.history),3)
        g.library.remove("Bounce")
        g.action("history")
        g.draw()
        g.action("defaults")
        g.action("restore 1")
        self.assertEqual(g.settings["brake_power"],525)
        self.assertEqual(g.settings["wall_restitution"],.30)

    def test_worker(self):
        values = dict(tuning.DEFAULTS, max_speed=650,wall_friction=.16)
        with ProcessPoolExecutor(max_workers=1) as pool:
            r = tuning.TimeTrial(values,2,pool,"Fast")
            r.launch()
            params = r.future.result(timeout=30)
            for _ in range(1200):
                r.tick((0,0))
                if r.target:
                    break
            self.assertTrue(r.target)
            self.assertEqual(r.params,params)
            self.assertEqual(r.driver.physics.max_speed,650)
            r.close()
            self.assertIsNone(r.future)

