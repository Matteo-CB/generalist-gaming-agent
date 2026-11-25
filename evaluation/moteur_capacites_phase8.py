"""Diagnose stalled policies and validate bounded, executable skill hypotheses."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from evaluation.promotion_phase8 import inscrire_preuves


@dataclass(frozen=True)
class Hypothese:
    incident: str
    intervention: str
    mecanique: str


HYPOTHESES=(
    Hypothese("clics_repetes_meme_point","grille_revelation","reveler"),
    Hypothese("attente_sans_demarrage","retroaction_impulsionnelle","impulsion"),
    Hypothese("cycle_sans_collecte","navigation_graphe_visuel","collecte"),
)
MECANIQUES=tuple(h.mecanique for h in HYPOTHESES)


def paire(banc):
    episodes={e["politique"]:e for e in banc.get("episodes",[])}
    if not {"minimal","expert"}<=episodes.keys():
        return None
    a,b=episodes["minimal"],episodes["expert"]
    if a["progression"] is None or b["progression"] is None:
        return None
    return a,b


def decouvrir(bancs):
    diagnostics={}
    for b in bancs:
        r=paire(b)
        if r is None:
            continue
        reference,_=r
        phases=Counter(reference["phases"])
        decisions=sum(phases.values())
        for h in HYPOTHESES:
            if h.mecanique!=b["mecanique"] or reference["progression"]>.10 or not decisions:
                continue
            compteur={
                "clics_repetes_meme_point":phases["clic"]+phases["demarrage_clic"],
                "attente_sans_demarrage":phases["attente"],
                "cycle_sans_collecte":phases["navigation"],
            }[h.incident]
            if compteur/decisions>=.55:
                diagnostics[h.mecanique]=h
    return tuple(diagnostics.values())


def juger(h, selection, confirmation):
    selection=[paire(b) for b in selection if b["mecanique"]==h.mecanique and paire(b) is not None]
    cas=[(b,paire(b)) for b in confirmation if b["mecanique"]==h.mecanique and paire(b) is not None]
    ecarts=[b["progression"]-a["progression"] for _,(a,b) in cas]
    taches=defaultdict(list)
    for b,(a,c) in cas:
        taches[a["tache"]].append(c["progression"]-a["progression"])
    gain_sel=fmean(b["progression"]-a["progression"] for a,b in selection) if selection else None
    graines=len({a["graine"] for _,(a,_) in cas})
    positifs=len({a["graine"] for _,(a,b) in cas if b["progression"]>a["progression"]})
    degrades=sorted(t for t,v in taches.items() if fmean(v)<0)
    nouveaux_echecs=sum(a["progression"]>0 and b["progression"]==0 for _,(a,b) in cas)
    qualifie=(gain_sel is not None and gain_sel>0 and len(taches)>=2 and positifs>=3
              and not degrades and not nouveaux_echecs and fmean(ecarts)>0)
    decision=("retenir_recherche" if qualifie else "conserver_en_experimentation")
    return {**asdict(h),"delta_developpement":gain_sel,"delta_confirmation":fmean(ecarts) if ecarts else None,
            "paires":len(ecarts),"taches":sorted(taches),"graines":graines,"graines_avec_gain":positifs,
            "taches_degradees":degrades,"nouveaux_echecs":nouveaux_echecs,
            "decision":decision,"promotion_c08":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--developpement",type=Path,required=True)
    p.add_argument("--confirmation",type=Path,required=True)
    p.add_argument("--registre",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--executer-gameworld",type=Path)
    a=p.parse_args()
    dev=a.developpement.read_bytes()
    selection=json.loads(dev)["bancs"]
    hypotheses=decouvrir(selection)
    if a.executer_gameworld:
        if a.confirmation.exists():
            p.error("L'exécution n'écrase jamais une confirmation existante.")
        if not hypotheses:
            p.error("Aucune hypothèse bornée détectée.")
        modes=[h.mecanique for h in hypotheses]
        subprocess.run([sys.executable,"-m","evaluation.banc_capacites_phase8",
                        "--gameworld",str(a.executer_gameworld),"--lot","confirmation",
                        "--sortie",str(a.confirmation),"--mecaniques",*modes],check=True)
    brut=a.confirmation.read_bytes()
    confirmation=json.loads(brut)["bancs"]
    rapport={"developpement_sha256":hashlib.sha256(dev).hexdigest(),
             "confirmation_sha256":hashlib.sha256(brut).hexdigest(),
             "hypotheses":[juger(h,selection,confirmation) for h in hypotheses],"promotion_c08":False}
    f=inscrire_preuves(a.registre,rapport)
    rapport["entree_immuable"]=f.name
    a.sortie.write_text(json.dumps(rapport,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
