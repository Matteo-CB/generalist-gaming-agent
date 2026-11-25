"""Verify action parity on identical public observations outside variant activation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.candidat_phase8_minimale import phase8_minimale
from agent.protocole import Observation
from evaluation.revisions_phase8 import revision_phase8
from harnais_local.chargeur import charger_registre_jeux


def relire(jeux, traces, images, champion):
    resultats={}
    for trace in traces:
        jeu=trace["jeu"]
        if jeu not in jeux or not jeux[jeu]["published"]:
            raise ValueError(f"Jeu absent du registre public : {jeu}")
        catalogue=jeux[jeu]
        controles=catalogue.get("controls","")
        regles=catalogue.get("description","")
        w,h=catalogue.get("viewport",[1600,1000])
        acteurs=[champion(),*(phase8_minimale(champion,trajectoire=t,masque=m)()
                              for t,m in ((True,False),(False,True),(True,True)))]
        ecarts=[]
        for entree in trace["captures"]:
            image=(images/entree["file"]).read_bytes()
            obs=Observation(image,entree["s"],frame=entree["frame"],info={
                "controls":controles,"description":regles,"width":w,"height":h,
            })
            actions=[agent.step(obs,[]) for agent in acteurs]
            reference=(actions[0].tool,actions[0].params,actions[0].meta)
            if any((a.tool,a.params,a.meta)!=reference for a in actions[1:]):
                ecarts.append(entree["frame"])
        resultats[jeu]={"instantanes":len(trace["captures"]),"ecarts_actions":ecarts}
    return resultats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donnees",type=Path,required=True)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--captures",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    jeux=charger_registre_jeux(a.donnees)["games"]
    traces=json.loads(a.trace.read_bytes())
    champion, sha=revision_phase8("champion")
    jeux=relire(jeux,traces,a.captures,champion)
    a.sortie.write_text(json.dumps({"champion_sha256":sha,"jeux":jeux},indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
