"""Capture only the public GGA observation surface for independent HUD annotation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from agent.candidat_phase8_minimale import phase8_minimale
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
    p.add_argument("--acteur", choices=("champion", "combine"), default="champion")
    a = p.parse_args()
    if a.secondes <= 0 or a.intervalle <= 0 or a.limite_captures <= 0:
        p.error("Durées et limite de captures positives requises")
    resoudre_donnees(a.donnees)
    from gga.game import Game
    from gga.spec import load_games

    a.captures.mkdir(exist_ok=True,parents=True)
    champion, empreinte = revision_phase8("champion")
    fabriquer = phase8_minimale(champion) if a.acteur == 'combine' else champion
    resultats = []
    for spec in load_games().values():
        if not spec.published or a.jeux and spec.id not in a.jeux:
            continue
        agent = fabriquer()
        game = Game(spec.id)
        captures = []
        phases = Counter()
        refus = 0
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
                retour = game.handle_tool(action.tool,action.params)
                phases[action.meta.get("phase",action.tool)] += 1
                refus += not retour["ok"] and retour.get("error") != "episode is stopped"
        finally:
            game.stop()
        resultats.append({"jeu":spec.id,"champion_sha256":empreinte,"acteur":a.acteur,
                          "captures":captures,"score_api":game.get_score(),"lecteur_api":game.reader is not None,
                          "secondes":a.secondes,"phases":dict(phases),"refus":refus})
        print(spec.id,a.acteur,game.get_score(),refus,flush=True)
    a.sortie.write_text(json.dumps(resultats,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
