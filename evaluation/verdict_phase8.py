"""Compute C08 from unmodified benchmark artifacts."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from evaluation.promotion_phase8 import Mesure8, decider_promotion, empreinte, inscrire_preuves


FAMILLES_PUBLIQUES={"asteroid_capitalist":"ressources","blarglike":"exploration",
                    "cavebots":"raisonnement","off_line":"interception"}
TITRES_COMBAT={"2d":"gamedojo_hollowknight","terraria":"gamedojo_terraria"}
FAMILLES_PROTEGEES={"interception","plateformes","evitement","puzzle"}


def appariement(d, p):
    attendus, valeurs = set(), {}
    def cle(f, j, t, g, r):
        return f,j,f"{t}/{g}/{r}"
    for b in ("protection","confirmation"):
        bloc=p[b+"_gameworld"]
        for jeu,tache,graines,famille in bloc:
            n=p["gameworld_repetitions_plateformes"] if famille=="plateformes" else 1
            attendus.update(cle(famille,jeu,tache,g,r) for r in range(n) for g in graines)
        fichier=d/f"phase8-gameworld-{b}.json"
        if not fichier.is_file():
            continue
        brut=json.loads(fichier.read_bytes())
        for partie in brut["resultats"]:
            for e in partie["banc"]["episodes"]:
                variant=e["politique"]
                if variant in {"champion","phase8"}:
                    k=cle(partie["famille"],partie["jeu"],partie["tache"],e["graine"],partie["repetition"])
                    valeurs.setdefault(k,{})[variant]=e["progression"]
    c=p["confirmation_combat"]
    attendus.update(cle("combat",TITRES_COMBAT[t.split("/")[0]],t,g,0) for t in c["cas"] for g in c["graines"])
    for n in ("A","B"):
        f=d/f"phase8-combat-mural-{n}.json"
        if f.is_file():
            o=json.loads(f.read_bytes())
            for variant, ex in (("champion","champion"),("phase8","adaptatif")):
                for ep in o["resultats"].get(ex,{}).get("episodes",[]):
                    t=ep["cas"]
                    k=cle("combat",TITRES_COMBAT[t.split("/")[0]],t,ep["graine"],0)
                    valeurs.setdefault(k,{})[variant]=1. if ep["victoire"] else ep["degats"]
    for jeu in p["kaggle_public"]["jeux"]:
        attendus.update(cle(FAMILLES_PUBLIQUES[jeu],jeu,"officiel",g,0) for g in p["kaggle_public"]["graines"])
    f=d/"phase8-kaggle-public-local.json"
    if f.is_file():
        for episode in json.loads(f.read_bytes()):
            n={"ee17efc":"champion","phase8":"phase8"}[episode["version"]]
            for jeu, m in episode["rapport"]["jeux"].items():
                k=cle(FAMILLES_PUBLIQUES[jeu],jeu,"officiel",episode["graine"],0)
                valeurs.setdefault(k,{})[n]=m["score_normalise"] if m["minutes"]==p["kaggle_public"]["minutes_qualification"] else None
    mesures=[Mesure8(*k,v.get("champion"),v.get("phase8")) for k,v in valeurs.items()]
    return mesures,attendus


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--donnees",type=Path,required=True)
    a.add_argument("--preuve",type=Path,required=True)
    a.add_argument("--sortie",type=Path,required=True)
    a.add_argument("--registre",type=Path,required=True)
    args=a.parse_args()
    fichier=Path(__file__).with_name("protocole_phase8.json")
    p=json.loads(fichier.read_bytes())
    paires,attendus=appariement(args.donnees,p)
    v=json.loads(args.preuve.read_bytes())
    bilan=decider_promotion(p["champion"],v["challenger"],paires,attendus,FAMILLES_PROTEGEES,p,v)
    bilan["protocole_sha256"]=empreinte(fichier)
    bilan["preuves"]=v
    bilan["statut"]="PROMU" if bilan["qualifie"] else "NON VALIDÉ"
    bilan["paires_completes"]=sum(m.reference is not None and m.candidat is not None for m in paires)
    bilan["paires_attendues"]=len(attendus)
    nom=inscrire_preuves(args.registre,bilan)
    args.sortie.write_text(json.dumps(bilan,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(bilan["statut"],nom.name, bilan["criteres"])

if __name__=="__main__":
    main()
