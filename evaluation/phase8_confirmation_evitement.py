import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent.candidat_phase8 import AgentPhase8
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8
from evaluation.voie_libre_phase8 import trajectoire_libre


def main():
    p = argparse.ArgumentParser(description="Confirmation indépendante de l'évitement par trajectoire libre.")
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--champion-exact", action="store_true")
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    nom_cfg = ("protocole_evitement_champion_exact.json" if a.champion_exact
               else "protocole_confirmation_evitement_phase8.json")
    cfg = json.loads(Path(__file__).with_name(nom_cfg).read_bytes())
    leaderboard_local.RACINE = Path(os.environ.get("GGA_REPO_SOURCE", leaderboard_local.RACINE))
    champion, sha = revision_phase8("champion")
    variante = (trajectoire_libre(champion) if a.champion_exact else
                lambda: AgentPhase8(dosage=False, trajectoire=True))
    acteurs = {"champion":lambda _: champion().step, "voie_libre":lambda _: variante().step}
    os.chdir(source)
    sys.path.insert(0,str(source))
    rapport = {"protocole":cfg,"champion_code_sha256":sha,"champion_exact":a.champion_exact,"bancs":[]}
    for jeu, tache, graines in cfg["jeux"]:
        for j, graine in enumerate(graines):
            for i in range(cfg["repetitions"]):
                ordre = cfg["modes"][::(-1 if (i+j)%2 else 1)]
                try:
                    banc = asyncio.run(mesurer(source,jeu,[graine],cfg["budget"],[tache],ordre,
                                                a.port,True,True,acteurs,horloge=True))
                except RuntimeError as e:
                    banc = {"jeu":jeu,"tache":tache,"graine":graine,"erreur":str(e)}
                banc["repetition"] = i
                rapport["bancs"].append(banc)
                sortie.write_text(json.dumps(rapport,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
