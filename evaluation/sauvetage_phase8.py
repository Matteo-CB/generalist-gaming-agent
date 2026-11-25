"""Paired wall-clock ablations of the phase 8 minimal challenger."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent.candidat_phase8_minimale import phase8_minimale
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--lot", choices=("selection", "confirmation"), required=True)
    p.add_argument("--challenger", choices=("trajectoire", "masque", "combine"))
    p.add_argument("--port", type=int, default=8590)
    p.add_argument("--protocole", type=Path)
    a = p.parse_args()
    if (a.lot == "confirmation") != bool(a.challenger):
        p.error("Indiquer un challenger uniquement pour la confirmation.")
    cfg = json.loads((a.protocole or Path(__file__).with_name("protocole_sauvetage_phase8.json")).read_bytes())
    src, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    leaderboard_local.RACINE = Path(os.getenv("GGA_REPO_SOURCE", leaderboard_local.RACINE))
    champion, sha = revision_phase8("champion")
    acteurs = {"champion": champion, **{
        n: phase8_minimale(champion, trajectoire=n != "masque", masque=n != "trajectoire")
        for n in cfg["modes"][1:]
    }}
    modes = ["champion", a.challenger] if a.challenger else cfg["modes"]
    externes = {n: (lambda _, c=acteurs[n]: c().step) for n in modes}
    os.chdir(src)
    sys.path.insert(0, str(src))
    rapport = {"lot":a.lot,"champion_sha256":sha,"cadence_s":.2,"configuration":cfg,"bancs":[]}
    for j, (jeu,tache,graines,famille,n) in enumerate(cfg[a.lot]):
        for k, graine in enumerate(graines):
            for rep in range(n):
                i=(j+k+rep)%len(modes)
                ordre=modes[i:]+modes[:i]
                try:
                    b=asyncio.run(mesurer(src,jeu,[graine],cfg["budget"],[tache],ordre,a.port,
                                           True,True,externes,horloge=True))
                except RuntimeError as exc:
                    b={"jeu":jeu,"tache":tache,"graine":graine,"erreur":str(exc)}
                rapport["bancs"].append({**b,"famille":famille,"repetition":rep})
                sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
