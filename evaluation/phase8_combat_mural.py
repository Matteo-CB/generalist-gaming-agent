"""GameDojo confirmation on the native wall-clock timing interface."""
from __future__ import annotations

import argparse,io,json,sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter,sleep

from PIL import Image
from agent.protocole import Observation
from evaluation.navigateur import quantiles_ms
from evaluation.phase6_combat import paquet
from evaluation.phase2_gamedojo import MACROS
from evaluation.phase8_combat import STRATEGIES8,PROTOCOLE8
from evaluation.revisions_phase8 import revision_phase8


def jouer(env, bossbench, acteur, temoin, graine, budget):
    image, _ = env.reset(seed=graine,options={"tier":"normal"})
    debit=perf_counter()
    etat={}
    phases=Counter()
    pertes,latences,refus=0,[],0
    rng=Random(graine)
    for i in range(budget):
        capture=perf_counter()
        if acteur:
            jpeg=io.BytesIO()
            Image.fromarray(image).save(jpeg,format="JPEG",quality=86)
            obs=Observation(jpeg.getvalue(),capture-debit,last_action=etat,info={
                "width":image.shape[1],"height":image.shape[0],"description":"Stay alive and hit the opponent.",
                "controls":"Use A and D to move. Space to jump. J to attack."})
            acte=acteur.step(obs,[])
            entree,ok=paquet(acte,bossbench)
            phases[acte.meta.get("expert_combat",acte.meta.get("phase",acte.tool))]+=1
            if perf_counter()-capture >= .19:
                entree,ok=bossbench.format_packet([()]*6),False
                pertes+=1
            etat={"ok":ok,"tool":acte.tool}
            refus+=not ok
        else:
            combinaison=("J",) if temoin=="tir_constant" else rng.choice(tuple(MACROS.values()))
            entree=bossbench.format_packet([combinaison]*6)
        latences.append(1000*(perf_counter()-capture))
        image,_,fini,tronque,etat_juge=env.step(entree)
        if fini or tronque:
            break
        sleep(max(0.,debit+(i+1)*.2-perf_counter()))
    verdict=env.unwrapped.verifier()
    return {"graine":graine,"decisions":i+1,"degats":float(verdict["boss_damage"]),
            "victoire":bool(verdict.get("win")),"refus":refus,"cadences_depassees":pertes,
            "phases":dict(phases),"latence_capture_decision_ms":quantiles_ms(latences),
            "lag_frames_dernier_pas":etat_juge["timing"]["lag_frames"],"wall_s":perf_counter()-debit}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gamedojo",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--acteurs",nargs="+",required=True,choices=tuple(STRATEGIES8))
    p.add_argument("--bloc",choices=("A","B"),required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.gamedojo.resolve()/"environments/games/prototype"))
    import bossbench
    cfg=json.loads(PROTOCOLE8.read_bytes())["confirmation_combat"]
    cas=cfg["cas"][::2] if a.bloc=="A" else cfg["cas"][1::2]
    episodes={n:[] for n in a.acteurs}
    fabrique={**STRATEGIES8,"champion":revision_phase8("champion")[0]}
    for j,c in enumerate(cas):
        for k,g in enumerate(cfg["graines"]):
            ordre=a.acteurs if (j+k)%2==0 else list(reversed(a.acteurs))
            for n in ordre:
                env=bossbench.make_policy_env(c,time_mode="wallclock_rt")
                try:
                    bout=jouer(env,bossbench,fabrique[n]() if fabrique[n] else None,n,g,cfg["budget"])
                finally:
                    env.close()
                bout["cas"]=c
                episodes[n].append(bout)
                print(c,g,n,round(bout["degats"],4),bout["victoire"],flush=True)
            mesures={n:{"episodes":e,"moyenne":fmean(m["degats"] for m in e),
                       "zeros":sum(m["degats"]==0 for m in e),"victoires":sum(m["victoire"] for m in e)}
                     for n,e in episodes.items() if e}
            a.sortie.write_text(json.dumps({"mode":"wallclock_rt natif + cadence murale 200 ms","bloc":a.bloc,
                "coach":False,"config":cfg,"resultats":mesures},indent=2,ensure_ascii=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
