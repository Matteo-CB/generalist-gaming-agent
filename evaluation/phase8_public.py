"""Qualification locale sur les quatre exemples officiels, sans lecture parallèle du jeu."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase8 import AgentPhase8
from evaluation.navigateur import executer_banc_navigateur

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--minutes",type=float,required=True)
    p.add_argument("--graines",nargs="+",type=int,required=True)
    a=p.parse_args()
    rapports=[]
    for graine in a.graines:
        os.environ["GGA_SEED"]=str(graine)
        for n,agent in (("ee17efc",AgentPhase6),("phase8",AgentPhase8)):
            rapports.append({"version":n,"graine":graine,
                             "rapport":executer_banc_navigateur(a.minutes,construire_agent=agent,version=n)})
    a.sortie.write_text(json.dumps(rapports,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
