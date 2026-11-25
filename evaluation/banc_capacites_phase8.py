"""CPU benchmark for new isolated visual mechanics on independent games."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent.capacites_visuelles_phase8 import capacites_phase8
from agent.candidat_phase8_minimale import phase8_minimale
from agent.residu_impulsion_phase8 import ImpulsionResiduelle
from agent.grille_marquage_phase8 import GrilleAvecMarquage
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--lot", choices=("developpement", "confirmation"), required=True)
    p.add_argument("--port", type=int, default=8621)
    p.add_argument("--mecaniques", nargs="+", choices=("reveler","collecte","impulsion"))
    p.add_argument("--protocole",type=Path)
    a = p.parse_args()
    src,sortie=a.gameworld.resolve(strict=True),a.sortie.resolve()
    cfg=json.loads((a.protocole or Path(__file__).with_name("protocole_capacites_phase8.json")).read_bytes())
    leaderboard_local.RACINE=Path(os.getenv("GGA_REPO_SOURCE",leaderboard_local.RACINE))
    champion,sha=revision_phase8("champion")
    minimal=phase8_minimale(champion)
    os.chdir(src)
    sys.path.insert(0,str(src))
    rapport={"lot":a.lot,"protocole":cfg,"champion_code_sha256":sha,"bancs":[]}
    for i,(jeu,tache,graine,mode) in enumerate(cfg[a.lot]):
        if a.mecaniques and mode not in a.mecaniques:
            continue
        expert=capacites_phase8(minimal,fonctions=(mode,))
        acteurs={"champion":champion,"minimal":minimal,"expert":expert}
        if mode=="impulsion" and cfg.get("residu"):
            acteurs["expert_residu"]=capacites_phase8(minimal,fonctions=(mode,),fabrique_impulsion=ImpulsionResiduelle)
        if mode=="reveler" and cfg.get("marquage"):
            acteurs["expert_marque"]=capacites_phase8(minimal,fonctions=(mode,),fabrique_revelation=GrilleAvecMarquage)
        fabrique={nom:(lambda _,cl=cl:cl().step) for nom,cl in acteurs.items()}
        for r in range(cfg["repetitions"][a.lot]):
            bras=list(acteurs)
            d=(i+r)%len(bras)
            ordre=bras[d:]+bras[:d]
            try:
                banc=asyncio.run(mesurer(src,jeu,[graine],cfg["budget"][a.lot],[tache],ordre,a.port,
                                             True,True,fabrique,horloge=True,souris=True,cadence_s=cfg["cadence_s"],
                                             objectif_public=cfg.get("objectif_public",False)))
            except (RuntimeError,FileNotFoundError,KeyError) as exc:
                banc={"jeu":jeu,"tache":tache,"graine":graine,"erreur":str(exc)}
            rapport["bancs"].append({**banc,"repetition":r,"mecanique":mode})
            temporaire=sortie.with_suffix(".tmp")
            temporaire.write_text(json.dumps(rapport,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
            temporaire.replace(sortie)


if __name__=="__main__":
    main()
