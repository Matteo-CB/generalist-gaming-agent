"""Run the command-mask ablation on two independent public runner games."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from evaluation import leaderboard_local
from evaluation.masque_commandes_phase8 import commandes_masquees
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8
from evaluation.voie_libre_phase8 import trajectoire_libre


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--evitement", action="store_true")
    a = p.parse_args()
    protocole = "protocole_evitement_commandes_phase8.json" if a.evitement else "protocole_masque_phase8.json"
    cfg = json.loads(Path(__file__).with_name(protocole).read_bytes())
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    leaderboard_local.RACINE = Path(os.environ.get("GGA_REPO_SOURCE", leaderboard_local.RACINE))
    champion, sha = revision_phase8("champion")
    challenger = commandes_masquees(champion)
    os.chdir(source)
    sys.path.insert(0,str(source))
    variantes = {"champion":lambda _:champion().step, "champion_commandes":lambda _:challenger().step}
    libre = trajectoire_libre(champion)
    variantes["voie_libre"] = lambda _:libre().step
    rapport = {"configuration":cfg,"champion_sha256":sha,"bancs":[]}
    for j, (jeu,tache,graines) in enumerate(cfg["jeux"]):
        for i, graine in enumerate(graines):
            rotation = (i+j) % len(cfg["modes"])
            ordre = cfg["modes"][rotation:]+cfg["modes"][:rotation]
            banc = asyncio.run(mesurer(source,jeu,[graine],cfg["budget"],[tache],ordre,a.port,
                                        True,True,variantes,horloge=True))
            rapport["bancs"].append(banc)
            sortie.write_text(json.dumps(rapport,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
