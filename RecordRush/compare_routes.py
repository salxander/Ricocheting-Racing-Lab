"""Repeat the V3.9 rolling-start route comparison with identical starting information."""
from check_obstacles import scenario
from perception import Reaction
from preview import preview
from rivals import BASE, NAMES, LineDriver, equipment, search


def compare(level):
    setup = ("stock", "stock", False)
    track, physics, walls = equipment(setup)
    known = scenario(False, 0)
    track.patches = known
    track.layout.max_steps = 3600

    def score(params, tactic):
        driver = LineDriver(track.layout, params, physics)
        driver.tactic = tactic
        result = preview(track, Reaction(level, driver, known, known), level >= 2,
                         physics=physics, collision=walls)
        if result is None:
            raise RuntimeError(f"{NAMES[level]} did not finish a valid preview")
        return result[0]

    winner = search(setup, level, BASE[level], 42, known)
    return score(BASE[level], 1.), score(*winner)


if __name__ == "__main__":
    print("Rival       Before   After   Seconds saved")
    for i, name in enumerate(NAMES):
        before, after = compare(i)
        print(f"{name:<10} {before:7d} {after:7d} {(before-after)/60:15.2f}")

