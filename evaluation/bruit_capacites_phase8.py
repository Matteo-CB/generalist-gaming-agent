"""Measure wall-clock A/A variability and exact policy parity on protected cases."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path

from agent.capacites_visuelles_phase8 import capacites_phase8
from agent.candidat_phase8_minimale import phase8_minimale
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    source,sortie=a.gameworld.resolve(strict=True),a.sortie.resolve()
    cfg=json.loads(Path(__file__).with_name("protocole_bruit_phase8.json").read_bytes())
    leaderboard_local.RACINE=Path(os.getenv("GGA_REPO_SOURCE",leaderboard_local.RACINE))
    roi,sha=revision_phase8("champion")
    Variante=capacites_phase8(phase8_minimale(roi))

    def pilote(_):
        champion=roi()
        def pas(obs,outils):
            return champion.step(obs,outils)
        return pas

    os.chdir(source)
    sys.path.insert(0,str(source))
    r={"config":cfg,"champion_sha256":sha,"bancs":[]}
    for j,(jeu,tache,graines) in enumerate(cfg["jeux"]):
        for i,g in enumerate(graines):
            for k in range(cfg["repetitions"]):
                essais=Counter()
                ecarts=Counter()
                traces={"a":[],"b":[]}
                def lire(_jeu,_tache,_graine,bras,_tour,obs,a):
                    traces[bras].append((copy.copy(obs),(a.tool,a.params,a.meta)))
                ordre=["a","b"][::(-1 if (j+i+k)%2 else 1)]
                d=asyncio.run(mesurer(source,jeu,[g],cfg["budget"],[tache],ordre,8624,
                                     True,True,{n:pilote for n in ordre},lire,horloge=True,
                                     souris=True,cadence_s=cfg["cadence_s"]))
                for bras,trace in traces.items():
                    acteur=Variante()
                    for obs,action in trace:
                        a=acteur.step(obs,[])
                        ecarts[bras]+=int((a.tool,a.params,a.meta)!=action)
                        essais[bras]+=1
                r["bancs"].append({**d,"repetition":k,"relecture":dict(essais),"divergences":dict(ecarts)})
                sortie.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
