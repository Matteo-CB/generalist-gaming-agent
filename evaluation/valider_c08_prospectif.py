"""Judge newly frozen external evidence under the approved prospective C08 gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean

from evaluation.promotion_phase8 import Mesure8, bootstrap


def verifier(plan, mesures, regles, sha_plan):
    jeux=plan["jeux"]
    ids=[j["jeu"] for j in jeux]
    c=regles["corpus_minimal"]
    seuil=regles["criteres_proposes"]
    if len(ids)!=len(set(ids)):
        raise ValueError("Jeu répété dans le plan gelé.")
    groupes=defaultdict(set)
    attendu=set()
    for j in jeux:
        graines=set(j["graines"])
        if len(graines)!=len(j["graines"]):
            raise ValueError(f"Graine répétée dans {j['jeu']}.")
        if len(graines)<c["graines_independantes_par_jeu"]:
            raise ValueError(f"Graines indépendantes insuffisantes dans {j['jeu']}.")
        if j["repetitions"]<c["repetitions_murales_compagnon"]:
            raise ValueError(f"Répétitions insuffisantes dans {j['jeu']}.")
        groupes[j["famille"]].add(j["jeu"])
        attendu.update((j["jeu"],g,r,b) for g in graines for r in range(j["repetitions"]) for b in ("champion","candidat"))
    familles={j["jeu"]:j["famille"] for j in jeux}
    protegees=set(plan["familles_protegees"])
    marges=plan["marges_aa"]
    preuve=mesures["technique"]
    couples={}
    identites=Counter()
    for e in mesures["episodes"]:
        k=e["jeu"],e["graine"],e["repetition"],e["acteur"]
        identites[k]+=1
        s=e["progression"]
        valide=(type(s) in (int,float) and 0<=s<=1 and e["mode"]=="mural" and e["gemma_actif"] is True
                and e["coach_sha256"]==plan["coach_sha256"] and e["gpu"]==plan["gpu"]
                and e["budget_s"]==plan["budget_s"] and e["revision"]==plan["revisions"].get(e["acteur"]))
        if valide:
            couples[k]=float(s)
    criteres={
        "plan":mesures["plan_sha256"]==sha_plan and bool(plan["normalisation_sha256"]),
        "corpus":len(ids)>=c["jeux_independants"] and len(groupes)>=c["familles"]
                 and all(j["split"]=="confirmation_reservee" for j in jeux),
        "protections":bool(protegees) and protegees<=set(groupes) and protegees<=set(marges)
                      and set(("interception","plateformes","evitement","puzzle"))<=protegees,
        "agents_complets_apparies":set(identites)==attendu and set(couples)==attendu
                                    and all(v==1 for v in identites.values()),
        "technique":preuve.get("parties_relais")==seuil["episodes_relais"]
                    and preuve.get("refus_relais")==seuil["refus_relais_max"]
                    and preuve.get("save_run_prive") is True and preuve.get("tests") is True
                    and preuve.get("revision")==plan["revisions"]["candidat"],
    }
    resultat={"promotion":False,"criteres":criteres,"paires_attendues":len(attendu)//2,
              "observations_invalides_ou_absentes":len(attendu-set(couples))}
    if not all(criteres[k] for k in ("plan","corpus","protections","agents_complets_apparies")):
        return resultat
    graines=defaultdict(list)
    for j,g,r,bras in sorted(attendu):
        if bras=="champion":
            graines[j,g].append((couples[j,g,r,"champion"],couples[j,g,r,"candidat"]))
    paires=[Mesure8(familles[j],j,str(g),fmean(x for x,y in es),fmean(y for x,y in es))
            for (j,g),es in graines.items()]
    def moyenne(paires, attr):
        return fmean(fmean(getattr(m,attr) for m in paires if m.jeu==jeu)
                     for jeu in {m.jeu for m in paires})
    refs={f:moyenne([m for m in paires if m.famille==f],"reference") for f in groupes}
    cand={f:moyenne([m for m in paires if m.famille==f],"candidat") for f in groupes}
    base,nouveau=fmean(refs.values()),fmean(cand.values())
    relatif=(nouveau-base)/base if base else None
    ic=bootstrap(paires)
    deltas={f:cand[f]-refs[f] for f in groupes}
    echecs=[sum(x==0 for k,x in couples.items() if k[-1]==b) for b in ("champion","candidat")]
    criteres.update(gain=relatif is not None and relatif>=seuil["gain_global_relatif_min"],ic_positif=ic[0]>0,
                    non_regression=all(deltas[f]>=0 and 0<=marges[f]<=1
                      and bootstrap([m for m in paires if m.famille==f])[0]>=-marges[f] for f in protegees),
                    echecs=echecs[1]<=echecs[0]+seuil["echecs_complets_en_plus_max"])
    resultat.update(promotion=all(criteres.values()),gain_relatif=relatif,ic95=ic,deltas=deltas,echecs=echecs)
    return resultat


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--mesures",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    regles=json.loads(Path(__file__).with_name("protocole_c08_prospectif_phase8.json").read_bytes())
    brut=a.plan.read_bytes()
    resultat=verifier(json.loads(brut),json.loads(a.mesures.read_bytes()),regles,hashlib.sha256(brut).hexdigest())
    a.sortie.write_text(json.dumps(resultat,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
