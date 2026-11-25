"""Capture only the public GGA observation surface for independent HUD annotation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.revisions_phase8 import revision_phase8
from harnais_local.chargeur import resoudre_donnees


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donnees", type=Path, required=True)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--secondes", type=float, default=15)
    p.add_argument("--intervalle", type=float, default=2.1)
    p.add_argument("--limite-captures", type=int, default=6)
    p.add_argument("--jeux", nargs="+")
    a = p.parse_args()
    if a.secondes <= 0 or a.intervalle <= 0 or a.limite_captures <= 0:
        p.error("Durées et limite de captures positives requises")
    resoudre_donnees(a.donnees)
    from gga.game import Game
    from gga.spec import load_games

    a.captures.mkdir(exist_ok=True,parents=True)
    champion, empreinte = revision_phase8("champion")
    resultats = []
    for spec in load_games().values():
        if not spec.published or a.jeux and spec.id not in a.jeux:
            continue
        agent = champion()
        game = Game(spec.id)
        captures = []
        try:
            outils = game.tools()
            game.initialize({"minutes": a.secondes/60})
            while not game.is_terminal():
                obs = game.get_observation()
                if obs.info.get("remaining_s") == 0:
                    break
                echeance = captures[-1]["s"] + a.intervalle if captures else 0.
                if obs.frame is not None and obs.image and obs.elapsed_s >= echeance and len(captures)<a.limite_captures:
                    chemin = a.captures/f"{spec.id}-{len(captures)}.jpg"
                    with chemin.open("xb") as fichier:
                        fichier.write(obs.image)
                    captures.append({"s":obs.elapsed_s,"frame":obs.frame,"file":chemin.name,
                                     "sha256":hashlib.sha256(obs.image).hexdigest()})
                action = agent.step(obs,outils)
                game.handle_tool(action.tool,action.params)
            resultats.append({"jeu":spec.id,"champion_sha256":empreinte,
                              "captures":captures,"score_api":game.get_score()})
        finally:
            game.stop()
    a.sortie.write_text(json.dumps(resultats,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
