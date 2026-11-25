"""Archive independently measured outcomes without filling missing C08 pairs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean, median


def jeux(banc):
    resultats=defaultdict(lambda: defaultdict(list))
    erreurs=[]
    for b in banc["bancs"]:
        if "erreur" in b:
            erreurs.append({k:b[k] for k in ("jeu","tache","graine","erreur") if k in b})
        for e in b.get("episodes",[]):
            resultats[b["jeu"]][e["politique"]].append(e)
    return {"bancs":len(banc["bancs"]),"erreurs":erreurs,"jeux":{
        jeu:{acteur:{
            "episodes":len(es),"graines":sorted({e["graine"] for e in es}),
            "scores":[e["score"] for e in es],
            "progressions":[e["progression"] for e in es],
            "moyenne_progression":fmean(progres) if (progres:=[e["progression"] for e in es if e["progression"] is not None]) else None,
            "echecs_complets":sum(e["progression"] == 0 for e in es),
            "refus":sum(e["refus"] for e in es),
            "phases":dict(sum((Counter(e["phases"]) for e in es),Counter())),
            "entrees":dict(sum((Counter(e.get("entrees_appliquees",{})) for e in es),Counter())),
        } for acteur,es in modes.items()} for jeu,modes in resultats.items()
    }}


def bruit(r):
    donnees=defaultdict(list)
    for b in r["bancs"]:
        a={e["politique"]:e.get("progression") for e in b.get("episodes",[])}
        if all(a.get(k) is not None for k in ("a","b")):
            donnees[b["jeu"]].append({
                "ecart_absolu":abs(a["a"]-a["b"]),
                "relectures":sum(b["relecture"].values()),
                "divergences":sum(b["divergences"].values()),
                "graine":b["episodes"][0]["graine"],
            })
    return {jeu:{"paires":len(es),"graines":len({x["graine"] for x in es}),
                 "ecarts_aa":[x["ecart_absolu"] for x in es],
                 "ecart_max":max(x["ecart_absolu"] for x in es),
                 "relectures":sum(x["relectures"] for x in es),"divergences":sum(x["divergences"] for x in es)}
            for jeu,es in donnees.items()}


def residu(r):
    def score(d):
        return fmean(v["score"] for v in d.values() if isinstance(v,dict))
    return {"couverture":fmean(e["taux_couverture"] for e in r["resultats"]),
            "niveaux_confirmation":r["config"]["confirmation"][1],
            "scores":{n:fmean(score(e[n]) for e in r["resultats"]) for n in ("reference","residu","prudent")},
            "pire_profil":{n:min(score(e[n]) for e in r["resultats"]) for n in ("reference","residu","prudent")},
            "cellules_actives":sum(e["active"] for e in r["calibration"])}


def gpu(r):
    jeu=defaultdict(lambda: defaultdict(list))
    for p in r["episodes"]:
        jeu[p["mode"]][p["acteur"]].append(p)
    return {"device":r["device"],"mesure":r["mode"],"pic_vram_gio":r["pic_vram_gio"],
            "episodes":len(r["episodes"]),
            "appels_gemma":sum(len(p["gemma"]) for p in r["episodes"]),
            "conseils_valides":sum(c["plan"] for p in r["episodes"] for c in p["gemma"]),
            "jeux":{j:{n:{"scores":[p["score"] for p in es],
                          "appels_gemma":sum(len(p["gemma"]) for p in es),
                          "plans":sum(c["plan"] for p in es for c in p["gemma"]),
                          "latence_mediane_ms":median(l) if (l:=[m for p in es for m in p["latence_ms"]]) else None,
                          "retards":sum(p["retard"] for p in es)}
                      for n,es in modes.items()} for j,modes in jeu.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donnees",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    r={"statut":"PHASE 8 OUVERTE / NON VALIDÉE",
       "champion":"ee17efc264aadb73717a93617308af862b54ef58",
       "candidat_precedent":"ed22dac46a152daed7b409e2542fa2ca24d0272e",
       "c08":{"historique_paires":35,"attendues":43,"scores_publics_manquants":8,"promotion":False},
       "c08_prospectif":{"adopte":True,"applique_aux_resultats_presents":False,
                        "raison":"Pas de nouveau lot réservé de 16 jeux indépendants et huit familles avec Gemma."},
       "c07":{"derniere_reference":58876273,"score_public":.082,"soumission":False}}
    empreintes={}
    for nom,transformer in (("developpement",jeux),("confirmation",jeux),("transfert",jeux),("graine-native",jeux),("marquage",jeux),("bruit",bruit),
                            ("residu-confiance",residu),("moteur",lambda x:x),("gpu",gpu),
                            ("relais",lambda x:{k:x[k] for k in ("parties_reconnues","actions_refusees","ok","latence_max_ms")})):
        fichier=a.donnees/f"phase8e-{nom}.json"
        if fichier.is_file():
            octets=fichier.read_bytes()
            r[nom]=transformer(json.loads(octets))
            empreintes[fichier.name]=hashlib.sha256(octets).hexdigest()
    r["preuves_sha256"]=empreintes
    a.sortie.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
