"""Open-loop clock diagnostic on the pre-registered browser episodes."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from agent.protocole import Action
from evaluation.phase4_gameworld import mesurer
from evaluation import leaderboard_local


def bande(nom, tour, mode):
    if nom=="05_breakout":
        cle="Space" if tour==0 else ("ArrowLeft",None,"ArrowRight",None)[tour%4]
        duree=95
    else:
        cle=(None,"ArrowLeft",None,None,"ArrowRight",None)[tour%6]
        duree=75
    return Action("press_key",{"key":cle,"hold_ms":duree},{"phase":"bande_fixe"}) if cle else Action("wait")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld",type=Path,required=True)
    p.add_argument("--jeu",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    conf=json.loads(Path(__file__).with_name("protocole_reprise_phase8.json").read_bytes())["diagnostic_horloge"]
    jeu,tache,graines=next(c for c in conf["jeux"] if c[0]==a.jeu)
    source,sortie=a.gameworld.resolve(strict=True),a.sortie.resolve()
    leaderboard_local.RACINE=Path(os.environ.get("GGA_REPO_SOURCE",leaderboard_local.RACINE))
    os.chdir(source)
    sys.path.insert(0,str(source))
    episodes=[]
    for g,graine in enumerate(graines):
        for rep in range(conf["repetitions_par_graine"]):
            modes=conf["modes"][::(-1 if (g+rep)%2 else 1)]
            for mode in modes:
                banc=asyncio.run(mesurer(source,jeu,[graine],conf["budget"],[tache],["hasard"],a.port,
                                          True,True,horloge=True,discipline=mode=="discipline",bande=bande))
                episode=banc["episodes"][0]
                episode.update(repetition=rep,mode=mode)
                episodes.append(episode)
                sortie.write_text(json.dumps({"jeu":jeu,"protocole":conf,"episodes":episodes},indent=2,
                                             ensure_ascii=False)+"\n",encoding="utf8")
                h=episode["horloge"]
                print(jeu,graine,rep,mode,episode["score"],h.get("retard_arrivee_creneau_ms",{}).get("p95"),flush=True)


if __name__=="__main__":
    main()
