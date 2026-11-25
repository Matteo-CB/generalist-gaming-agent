"""GameWorld phase 8, appareils de mesure identiques et épisodes préenregistrés."""
from __future__ import annotations

import argparse,json,os,sys
from pathlib import Path

from agent.candidat_phase8 import AgentPhase8
from evaluation.phase7_gameworld import campagne
from evaluation.revisions_phase8 import REVISIONS8, revision_phase8
from evaluation import leaderboard_local


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--lot",choices=("protection","confirmation"),required=True)
    p.add_argument("--acteurs",nargs="+",required=True,choices=(*REVISIONS8,"phase8","hasard"))
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--strategy",default="adaptatif")
    p.add_argument("--repeat",type=int)
    p.add_argument("--budget",type=int)
    p.add_argument("--protocole",type=Path)
    p.add_argument("--familles",nargs="+")
    args=p.parse_args()
    source=args.gameworld.resolve(strict=True)
    sortie=args.sortie.resolve()
    protocole=json.loads((args.protocole or Path(__file__).with_name("protocole_phase8.json")).read_bytes())
    lot=protocole[args.lot+"_gameworld"]
    if args.familles:
        lot=[spec for spec in lot if spec[3] in args.familles]
        if not lot:
            p.error("Aucun cas dans les familles choisies.")
    externes={}
    empreintes={}
    leaderboard_local.RACINE=Path(os.environ.get("GGA_REPO_SOURCE",leaderboard_local.RACINE))
    for n in args.acteurs:
        if n in REVISIONS8:
            classe, empreintes[n]=revision_phase8(n)
            externes[n]=(lambda _,c=classe:c().step)
        elif n=="phase8":
            externes[n]=(lambda _:AgentPhase8(strategie=args.strategy).step)
    os.chdir(source)
    sys.path.insert(0,str(source))
    echec_technique, resultats = [], []
    for j,(jeu,tache,graines,famille) in enumerate(lot):
        rep = (args.repeat if args.repeat is not None else protocole["gameworld_repetitions_plateformes"]) if famille=="plateformes" else 1
        for i in range(rep):
            ordre=args.acteurs if (i+j)%2==0 else list(reversed(args.acteurs))
            b=campagne(source,((jeu,tache,graines),),args.budget or protocole["gameworld_budget"],
                       ordre,args.port,politiques_externes=externes)
            for c in b["cas"]:
                c.update(famille=famille,repetition=i)
                (resultats if "banc" in c else echec_technique).append(c)
            sortie.write_text(json.dumps({"mode":"temps_reel_mural","lot":args.lot,"empreintes":empreintes,
                     "resultats":resultats,"echecs_techniques":echec_technique},ensure_ascii=False,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
