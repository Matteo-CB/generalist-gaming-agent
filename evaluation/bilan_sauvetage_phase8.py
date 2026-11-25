"""Summarize wall-clock comparisons while preserving the historical C08 gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

from evaluation.analyse_reprise_phase8 import resume_apparie
from evaluation.promotion_phase8 import Mesure8
from evaluation.verdict_phase8 import FAMILLES_PROTEGEES


def intervalle_hierarchique(familles):
    """Resample whole seed blocks, retaining repeated episodes from each seed."""
    rng=Random(18999)
    familles=list(familles)
    ll=sorted(fmean(
        fmean(fmean(rng.choices(graine,k=len(graine)))
              for graine in rng.choices(jeux,k=len(jeux)))
        for jeux in rng.choices(familles,k=len(familles))
    ) for _ in range(4000))
    return [ll[100],ll[3899]]


def muraux(rapport):
    tables=defaultdict(lambda: defaultdict(list))
    paires=defaultdict(list)
    modes={}
    for b in rapport["bancs"]:
        eps={e["politique"]:e for e in b.get("episodes",[]) }
        for n,e in eps.items():
            tables[b["jeu"]][n].append(e)
            if "champion" in eps and n!="champion":
                k=eps["champion"]
                if k["progression"] is not None and e["progression"] is not None:
                    paires[n].append(Mesure8(b["famille"],b["jeu"],f'{k["graine"]}/{b["repetition"]}/{b.get("tache")}',
                                             k["progression"],e["progression"]))
    for n, g in paires.items():
        familles=defaultdict(lambda: defaultdict(list))
        par_jeu=defaultdict(lambda: defaultdict(list))
        for p in g:
            familles[p.famille][p.jeu].append(p)
            par_jeu[p.jeu][p.repetition.split("/")[0]].append((p.reference,p.candidat))
        ref,cand=({c:fmean(fmean(getattr(p,v) for p in k) for k in jeux.values())
                   for c,jeux in familles.items()} for v in ("reference","candidat"))
        a,b=fmean(ref.values()),fmean(cand.values())
        blocs=[[[fmean(y-x for x,y in q) for q in par_jeu[jeu].values()] for jeu in jeux]
               for jeux in familles.values()]
        modes[n]={"n":len(g),"moyenne_reference":a,"moyenne_challenger":b,
                  "gain_relatif":(b-a)/a if a else None,"ic95_exploratoire":intervalle_hierarchique(blocs),
                  "echecs_reference":sum(p.reference==0 for p in g),
                  "echecs_challenger":sum(p.candidat==0 for p in g),
                  "delta_par_famille":{k:cand[k]-ref[k] for k in ref},
                  "regressions_protegees":[k for k in sorted(ref) if k in FAMILLES_PROTEGEES and cand[k]<ref[k]],
                  "appariement_par_jeu":{jeu:resume_apparie({jeu:q}) for jeu,q in par_jeu.items()}}
    jeux={j:{n:{"n":len(es),"progression":[e["progression"] for e in es],
                "refus":sum(e["refus"] for e in es),
                "activations_trajectoire":sum(e["phases"].get("inertie_explicite",0) for e in es)}
             for n,es in variantes.items()} for j,variantes in tables.items()}
    attendus=sum(len(g)*rep for _,_,g,_,rep in rapport["configuration"][rapport["lot"]])
    return {"couverture":len(rapport["bancs"]),"attendus":attendus,
            "incidents":[b for b in rapport["bancs"] if "erreur" in b],
            "jeux":jeux,"apparies":modes}


def delais(rapport):
    def scores(s):
        valeurs=[v for v in s.values() if isinstance(v,dict) and "reussites" in v]
        return {"score":fmean(v["score"] for v in valeurs),"reussites":sum(v["reussites"] for v in valeurs),
                "echecs":sum(v["echecs_complets"] for v in valeurs),
                "mae_application":s["mae_application"],
                "mecanique_reservee":s["impulsion_reservee"]}
    lots=defaultdict(list)
    for k in rapport["reference"].values():
        for mode,s in k.items():
            lots[mode].append(scores(s))
    for e in rapport["essais"]:
        lots[f'{e["mode"]}/{e["etiquettes"]}'].append(scores(e["transfert"]))
        if "controle_depuis_prediction" in e["transfert"]:
            lots[f'controle_depuis_prediction/{e["etiquettes"]}'].append(scores(e["transfert"]["controle_depuis_prediction"]))
    return {k:{"repetitions":len(v),"score_moyen":fmean(x["score"] for x in v),
               "reussites":sum(x["reussites"] for x in v),"echecs":sum(x["echecs"] for x in v),
               "score_mecanique_reservee":fmean(x["mecanique_reservee"]["score"] for x in v),
               "mae_application":fmean(z) if (z:=[x["mae_application"] for x in v if x["mae_application"] is not None]) else None}
            for k,v in lots.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entrees",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    empreintes={}
    def lire(nom):
        f=a.entrees/f"phase8d-{nom}.json"
        if not f.is_file():
            return None
        b=f.read_bytes()
        empreintes[nom]=hashlib.sha256(b).hexdigest()
        return json.loads(b)
    historique=json.loads((a.entrees/"phase8-verdict.json").read_bytes())
    r={"statut":"PHASE 8 OUVERTE / NON VALIDÉE",
       "reference":"ee17efc264aadb73717a93617308af862b54ef58",
       "reprise":"7fd1a56b3ebc1ddf91e95b5f86607fbd227e9b75",
       "c08_historique":{"paires":historique["paires_completes"],"attendues":historique["paires_attendues"],
                       "protocole_sha256":historique["protocole_sha256"],"scores_publics_manquants":8},
       "c07":{"officielle":58876273,"score":.082,"statut":"COMPLETE","nouvelle_soumission":False}}
    for n in ("selection","confirmation"):
        if d:=lire(n):
            r[n]=muraux(d)
    if d:=lire("hextris"):
        r["hextris_reserve"]=muraux(d)
    if d:=lire("delais-rgb"):
        r["delais_rgb"]=delais(d)
    if d:=lire("relais"):
        r["relais"]={k:d[k] for k in ("ok","parties_reconnues","actions_refusees","latence_max_ms","version")}
    for n in ("kaggle-qualification","relecture","provenance-score"):
        if d:=lire(n):
            r[n]=d
    if d:=lire("residu"):
        aggregate=defaultdict(list)
        for bloc in d["resultats"]:
            for mode,t in bloc.items():
                stats=[v for v in t.values() if isinstance(v,dict)]
                aggregate[mode].append((fmean(x["score"] for x in stats),sum(x["echecs_complets"] for x in stats),
                                        sum(x["reussites"] for x in stats),t["mae_application"]))
        r["predicteur_residuel"]={n:{"score":fmean(v[0] for v in m),"echecs":sum(v[1] for v in m),
                                    "reussites":sum(v[2] for v in m),"mae_application":fmean(v[3] for v in m)}
                                for n,m in aggregate.items()}
        r["predicteur_residuel"]["etiquettes"]=d["etiquettes"]
    for variante in ("champion","combine"):
        if d:=lire(f"public-{variante}"):
            r.setdefault("public",{})[variante]=[{
                "jeu":x["jeu"],"captures":len(x["captures"]),"lecteur_api":x["lecteur_api"],
                "score_api":x["score_api"],"refus":x["refus"],"secondes":x["secondes"],
            } for x in d]
        if d:=lire(f"hud-{variante}"):
            couverture=Counter(e["jeu"] for e in d if e["valeur_lisible"] is not None)
            r.setdefault("hud",{})[variante]={
                j:{"captures_lisibles":n,"maximum_visible":max(e["valeur_lisible"]
                   for e in d if e["jeu"]==j and e["valeur_lisible"] is not None)}
                for j,n in couverture.items()}
    r["preuves_sha256"]=empreintes
    a.sortie.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
