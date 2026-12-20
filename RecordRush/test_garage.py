import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from challenge import Career, Round
from garage import CARS, WALLS
from rivals import equipment, search, BASE


class GarageTests(unittest.TestCase):
    def test_old_purchases(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"career.json"
            for brakes, slick, hard in product((False,True),repeat=3):
                key = f"{int(brakes)}{int(slick)}{int(hard)}"
                path.write_text(json.dumps(dict(version=1, cash=130, unlocked=2,
                    wins=[1,1,0], owned=[brakes,slick,True], hard=hard,
                    memory={"0/"+key:list(BASE[0])}, records={key:428})))
                c = Career.read(path)
                self.assertEqual(c.key,key)
                self.assertEqual(c.records[c.key],428)
                r = Round(c,0)
                self.assertIn(r.memory_key,c.memory)
                self.assertEqual(r.world[1].brake_power,625 if brakes else 500)
                self.assertEqual(r.world[2].friction,.20 if slick else .32)
                self.assertEqual(c.cash,130)
                c.save(path)
                self.assertEqual(Career.read(path),c)

    def test_purchases(self):
        c = Career()
        self.assertFalse(c.equip(0,"jet"))
        self.assertEqual(c.setup,("stock","stock",False))
        c.cash = 5000
        for slot, catalog in enumerate((CARS,WALLS)):
            self.assertEqual(len(catalog),9)
            costs = [item.price for item in catalog.values()]
            self.assertEqual(costs,sorted(set(costs)))
            for key,item in catalog.items():
                before = c.cash
                self.assertTrue(c.equip(slot,key))
                c.equip(slot,"stock")
                c.equip(slot,key)
                self.assertEqual(c.cash,before-item.price)
        keys = set()
        for car,wall in product(CARS,WALLS):
            c.equip(0,car)
            c.equip(1,wall)
            for hard in (True,False):
                c.hard=hard
                keys.add(c.key)
                _,p,w = equipment(c.setup)
                self.assertEqual(p,CARS[car].physics)
                self.assertEqual(w,WALLS[wall].physics)
        self.assertEqual(len(keys),162)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"career.json"
            c.save(path)
            self.assertEqual(Career.read(path),c)

    def test_shared_setup(self):
        c = Career(cash=2000)
        for slot,key in ((0,"braker"),(1,"polish"),(0,"jet"),(1,"pinball")):
            c.equip(slot,key)
        r = Round(c,2)
        for v in (r.player,r.bot):
            self.assertEqual(v.car.physics,CARS["jet"].physics)
            self.assertEqual(v.wall.physics,WALLS["pinball"].physics)
        self.assertEqual(len(search(r.setup,2,r.params,42)),6)

