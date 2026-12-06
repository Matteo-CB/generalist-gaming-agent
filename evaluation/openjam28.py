"""A bench of twenty real web games that the arms of Phase 27 did not saturate.

The fifteen games of Phase 27 could not tell its arms apart: nine of the twelve scored ones were at the test
set's ceiling, because that ceiling is what random input reaches in two minutes. This bench takes twenty of the
test set's fifty-four games (alexchilton/gga-open-jam-games-test-set, prepared by evaluation.openjam27: nothing
of them is stored in this repository) by rules written before any arm of Phase 28 played one of them:

- the game's score reader gives a number, in play, in this bench's own harness, under idle and under the test
  set's random-input agent on two seeds (calibrated without a model: 54 games, 180 s each);
- the test set does not flag the game trivial, and it is not one of the competition's four public games;
- of the fifteen games of the Phase 27 duel, only those where 27-full stayed under the test set's ceiling;
- every kind the hidden games are said to cover is there: action, platformer, puzzle, shooter, racing, arcade,
  strategy and shop, with games of the keyboard and games of the mouse.

A raw score r is read three ways, none of which saturates at random play:

- score28 = q / (1 + q), with q = (r - idle) / (reference - idle). idle and reference are this bench's own, at
  its own duration: idle is the idle agent's 180 s, the reference the best of the test set's reference and of
  the two random seeds. 0.5 is the reference, 0.75 three times it; there is no ceiling to reach. A game that
  scores by itself and that random input does not help (reference within a tenth of idle, or under it: on the
  shop game idle reaches 67 and random clicks 37) takes twice its idle value as reference;
- the test set's own clipped score, kept for continuity with Phase 27;
- the share of the best arm of the duel, the only reading that exists for a game where neither idle nor
  random input ever scored (two games here): its value is whether an arm scores there at all.

    python -m evaluation.openjam28 <test set folder> <SDK folder> <output folder>
"""
import argparse
import json
from pathlib import Path

from evaluation.openjam27 import preparer

ECHANTILLON28 = ("far_from_ground_control", "nine_lives", "super_bunny", "theos_escape", "terraform", "glitched_15",
                 "sciara_of_colors", "lost_parents", "super_section", "reverse_ground_battle", "sopwith_back",
                 "junojs", "rainbow_right_there", "unicorn_castle_defense", "captain_katamov", "bridge_the_gap",
                 "hyperspace", "dive_and_pick", "lovely_drive", "lazer_car")
# What the calibration measured in this bench's harness, 180 s a run, on 2026-12-06: (idle agent's best value,
# best value of the test set's random-input agent over its seeds 0 and 1).
CALIBRATION28 = {
    "far_from_ground_control": (0., 751.), "nine_lives": (0., 0.), "super_bunny": (0., 650.), "theos_escape": (0., 0.),
    "terraform": (0., 89.), "glitched_15": (1., 5.), "sciara_of_colors": (0., 10.), "lost_parents": (0., 1.),
    "super_section": (0., 1568.), "reverse_ground_battle": (0., 1500.), "sopwith_back": (0., 2000.),
    "junojs": (0., 4867.), "rainbow_right_there": (67., 37.), "unicorn_castle_defense": (0., 75.),
    "captain_katamov": (0., 2300.), "bridge_the_gap": (0., 0.), "hyperspace": (5., 12.), "dive_and_pick": (0., 3.),
    "lovely_drive": (0., 4.), "lazer_car": (0., 346.)}
SEUL28 = .1                      # random input within this share of idle: the game scores by itself


def notation28(jeu, notation):
    """This bench's idle and reference for a game, from its calibration and the test set's reference (`notation`,
    or None); None when nothing ever scored there."""
    repos, hasard = CALIBRATION28[jeu]
    reference = max(hasard, float((notation or {}).get("reference") or 0.))
    source = "test set reference" if reference > hasard else "random input, 180 s, best of two seeds"
    if repos > 0. and reference-repos < SEUL28*repos:
        reference, source = 2.*repos, "twice idle (the game scores by itself)"
    if reference <= repos:
        return None
    return {"reference": reference, "idle": repos, "source": source}


def score28(brut, notation):
    """(q / (1 + q), q) for a raw value and this bench's notation; (None, None) without one."""
    if brut is None or not notation:
        return None, None
    rapport = (float(brut)-notation["idle"])/(notation["reference"]-notation["idle"])
    return (rapport/(1.+rapport) if rapport > 0. else 0.), rapport


def preparer28(jeu_de_test, sdk, sortie, jeux=ECHANTILLON28):
    """Prepare the bench's games as Phase 27 did and write this bench's notation beside the test set's."""
    specs = preparer(jeu_de_test, sdk, sortie, jeux)
    for jeu, spec in specs.items():
        spec["scoring28"] = notation28(jeu, spec["scoring"])
    (Path(sortie)/"jeux.json").write_text(json.dumps(specs, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    return specs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jeu_de_test", type=Path)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("sortie", type=Path)
    args = parser.parse_args()
    specs = preparer28(args.jeu_de_test, args.sdk, args.sortie)
    print(json.dumps({jeu: [spec["genre"], spec["scoring28"]] for jeu, spec in specs.items()}, ensure_ascii=False))
