"""Evidence appraisal and reversible promotion for the phase 8 protocol."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
from dataclasses import dataclass


def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Mesure8:
    famille: str
    jeu: str
    repetition: str
    reference: float | None
    candidat: float | None


def iqm(valeurs):
    n = len(valeurs)
    return sum(x * max(0., min(i+1, .75*n)-max(i, .25*n)) for i,x in enumerate(sorted(valeurs))) / (.5*n)


def distribuer(mesures):
    familles = defaultdict(lambda: defaultdict(list))
    for m in mesures:
        if m.reference is None or m.candidat is None:
            raise ValueError("Un score apparié manque.")
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (m.reference,m.candidat)):
            raise ValueError("Score non normalisé.")
        familles[m.famille][m.jeu].append((m.reference, m.candidat))
    return familles


def bootstrap(mesures, *, rondes=3000, graine=81153):
    groupes = distribuer(mesures)
    rng = Random(graine)
    familles = list(groupes.values())
    valeurs = []
    for _ in range(rondes):
        ecarts_famille = []
        for famille in rng.choices(familles,k=len(familles)):
            jeux = list(famille.values())
            ecarts_famille.append(fmean(
                fmean(b-a for a,b in rng.choices(jeu,k=len(jeu))) for jeu in rng.choices(jeux,k=len(jeux))
            ))
        valeurs.append(fmean(ecarts_famille))
    valeurs.sort()
    return [valeurs[round((rondes-1)*.025)],valeurs[round((rondes-1)*.975)]]


def decider_promotion(champion, candidat, mesures, attendus, protections, protocole, preuves):
    regles = protocole["regles"]
    identites = [(m.famille, m.jeu, m.repetition) for m in mesures]
    if len(set(identites)) != len(identites):
        raise ValueError("Une paire a été comptée deux fois.")
    valides = [m for m in mesures if m.reference is not None and m.candidat is not None]
    groupes = distribuer(valides)
    journal = {
        "champion":champion,"challenger":candidat,"active":champion,"qualifie":False,
        "incomplets":sorted(set(attendus)-{(m.famille,m.jeu,m.repetition) for m in valides}),
        "imprevus":sorted(set(identites)-set(attendus)),"criteres":{},
    }
    c = journal["criteres"]
    c["corpus"] = (not journal["incomplets"] and not journal["imprevus"]
        and len(groupes) >= regles["familles_min"]
        and len({jeu for f in groupes.values() for jeu in f}) >= regles["jeux_distincts_min"])
    c["technique"] = (preuves.get("relais_parties") == regles["parties_reinitialisees"]
        and preuves.get("relais_refus") == regles["refus_relais_max"]
        and preuves.get("prive_hors_ligne") is True and preuves.get("tests") is True)
    c["reproductible"] = preuves.get("reproductible") is True
    c["agents_complets_muraux"] = preuves.get("agents_complets_muraux") is True
    if valides:
        reference, nouveau = [
            {f:fmean(fmean(p[i] for p in j) for j in g.values()) for f,g in groupes.items()} for i in (0,1)
        ]
        a,b=fmean(reference.values()),fmean(nouveau.values())
        ic=bootstrap(valides)
        gains_par_jeu = {jeu for g in groupes.values() for jeu,j in g.items() if fmean(b-a for a,b in j) > 0}
        protegees = {f:[nouveau[f]-reference[f],bootstrap([m for m in valides if m.famille==f])[0]]
                     for f in protections if f in groupes}
        journal.update(reference=a,candidat_score=b,delta=b-a,relatif=((b-a)/a if a else None),
                       iqm_reference=iqm(list(reference.values())),iqm_candidat=iqm(list(nouveau.values())),
                       ic95=ic,protegees=protegees,gains_jeux=sorted(gains_par_jeu))
        c["gain_relative"] = a>0 and (b-a)/a >= regles["gain_relatif_min"]
        c["borne_positive"] = ic[0] > 0
        c["plusieurs_jeux"] = len(gains_par_jeu) >= regles["jeux_independants_avec_gain_min"]
        c["non_regression"] = (set(protegees)==set(protections) and all(
            d >= -regles["baisse_moyenne_familles_protegees_max"] and
            bas >= -regles["marge_ic_non_inferiorite_bruitee"] for d,bas in protegees.values()))
        c["echecs_complets"] = (sum(m.candidat==0 for m in valides) - sum(m.reference==0 for m in valides)
                                <= regles["echecs_complets_en_plus_max"])
    else:
        c["aucune_mesure"] = False
    if all(c.values()):
        journal.update(active=candidat,qualifie=True)
    return journal


def inscrire_preuves(repertoire, enregistrement):
    """Un nouvel enregistrement possède une adresse déterminée par ses octets."""
    repertoire=Path(repertoire)
    repertoire.mkdir(parents=True,exist_ok=True)
    octets=(json.dumps(enregistrement,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    nom=repertoire/(hashlib.sha256(octets).hexdigest()+".json")
    try:
        with nom.open("xb") as cible:
            cible.write(octets)
    except FileExistsError:
        if nom.read_bytes()!=octets:
            raise RuntimeError("Entrée de registre modifiée.")
    return nom
