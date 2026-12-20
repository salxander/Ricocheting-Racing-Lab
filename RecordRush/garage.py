"""Permanent career items. Keys are stable save identifiers."""
from dataclasses import dataclass, replace
from physics import STANDARD, CarPhysics
from wall_contact import DEFAULT_COLLISION, CollisionPhysics


@dataclass(frozen=True)
class Item:
    name: str
    price: int
    description: str
    physics: CarPhysics | CollisionPhysics


CARS = {
    "stock": Item("Stock", 0, "The original all-round car.", STANDARD),
    "braker": Item("Late Braker", 35, "Stronger brakes let you slow down later.", replace(STANDARD, brake_power=625)),
    "cruise": Item("Easy Rider", 45, "Gentle turns and a little less speed.",
                   replace(STANDARD, max_speed=575, steering_response=.1, slow_turn_reduction=35,
                           wheelbase=32, length=42, slow_turn_limit=165)),
    "compact": Item("Pocket Rocket", 75, "A small car that darts into gaps.",
                    replace(STANDARD, acceleration=375, length=36, width=18, wheelbase=27,
                            steering=18, grip=1450, slow_turn_reduction=30)),
    "grip": Item("Corner King", 160, "Holds tight turns but tops out sooner.",
                 replace(STANDARD, max_speed=550, grip=1950, brake_power=650, wheelbase=28,
                         steering=22, length=38, width=22, slow_turn_reduction=45)),
    "drift": Item("Ice Racer", 220, "Coasts a long way and runs wide in turns.",
                  replace(STANDARD, max_speed=625, friction=15, grip=900, steering=18,
                          length=44, width=18, wheelbase=34, brake_power=425)),
    "kart": Item("Go-Kart", 300, "Tiny body and sharp turns. Tap to steer.",
                 replace(STANDARD, length=32, width=14, wheelbase=19, steering=30,
                         max_speed=550, grip=2200, acceleration=525, slow_turn_reduction=55)),
    "heavy": Item("Road Train", 410, "Huge body. Start turning well in advance.",
                  replace(STANDARD, length=58, width=30, wheelbase=48, steering=23,
                          max_speed=625, acceleration=225, grip=1150, brake_power=400,
                          steering_response=.2, slow_turn_reduction=50, slow_turn_limit=105,
                          full_steering_speed=400)),
    "jet": Item("Afterburner", 550, "Explosive speed. Little time to react.",
                replace(STANDARD, max_speed=900, acceleration=775, brake_power=850,
                        grip=2600, length=48, width=16, wheelbase=32, steering=26,
                        slow_turn_reduction=65, steering_response=.1, slow_turn_limit=150,
                        full_steering_speed=450)),
}

WALLS = {
    "stock": Item("Stock", 0, "The original wall bounce and scrape.", DEFAULT_COLLISION),
    "soft": Item("Soft Touch", 40, "Gentler bounce. The car settles sooner.",
                 CollisionPhysics(.15, .32, 9, 12)),
    "polish": Item("Polished Rails", 60, "Lose less speed when brushing a wall.",
                   CollisionPhysics(.25, .20, 7, 9)),
    "rubber": Item("Rubber Rails", 100, "Bounce away with a little extra push.",
                   CollisionPhysics(.45, .30, 7, 10)),
    "pads": Item("Crash Pads", 150, "Hits stop quickly with almost no bounce.",
                 CollisionPhysics(.05, .52, 18, 22)),
    "slide": Item("Sideways", 210, "Slide sideways for longer after a hit.",
                  CollisionPhysics(.30, .14, 2, 12)),
    "sticky": Item("Velcro Walls", 285, "A scrape takes a big bite out of speed.",
                   CollisionPhysics(.10, .92, 16, 16)),
    "spin": Item("Spin Cycle", 380, "Glancing hits can send you spinning.",
                 CollisionPhysics(.55, .36, 5, 5)),
    "pinball": Item("Pinball", 500, "Wild rebounds. Aim for the next bend.",
                    CollisionPhysics(.95, .04, 3, 6)),
}
CATALOGS = (CARS, WALLS)


