"""Recherche locale par archive de diversité et sélection multi-fidélité."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from agent.candidat import AgentCandidat
from agent.reflexes_recherche import Politique, ReflexeVisuel
from evaluation.recherche_environnements import DEVELOPPEMENT, ENTRAINEMENT, TOURS_COMPLETS, VALIDATION, mesurer


RACINE = Path(__file__).resolve().parents[1]
GRAINES_TRAIN = (61, 127)
GRAINES_DEV = (239, 257, 283)
GRAINES_FINALES = (1031, 1061, 1097, 1129, 1153)
PALIERS = {"entrainement": (ENTRAINEMENT, GRAINES_TRAIN, 42), "developpement": (DEVELOPPEMENT, GRAINES_DEV, 72)}
SOURCES = (
    "evaluation/recherche_environnements.py", "agent/reflexes_recherche.py",
    "agent/vision_locale.py", "agent/candidat.py", "agent/protocole.py", "entrainement/laboratoire.py",
)


def empreintes() -> dict[str, str]:
    return {f: sha256((RACINE / f).read_text(encoding="utf-8").encode("utf-8")).hexdigest() for f in SOURCES}


def identifiant(politique: Politique) -> str:
    contenu = json.dumps(asdict(politique), sort_keys=True, separators=(",", ":"))
    return sha256(contenu.encode()).hexdigest()[:12]


def echantillon(alea: random.Random) -> Politique:
    return Politique(**{nom: alea.choice(options) for nom, options in Politique.CHOIX.items()})


def recombiner(alea: random.Random, parents: list[Politique]) -> Politique:
    gauche, droite = (asdict(alea.choice(parents)) for _ in range(2))
    genes = {nom: alea.choice((gauche[nom], droite[nom])) for nom in Politique.CHOIX}
    for nom in alea.sample(list(genes), k=alea.choice((1, 1, 2, 3))):
        genes[nom] = alea.choice([valeur for valeur in Politique.CHOIX[nom] if valeur != genes[nom]])
    return Politique.lire(genes)


def rang(bilan: dict) -> tuple:
    pire_famille = min(
        sum(e["score"] for e in bilan["episodes"] if e["famille"] == f) /
        sum(e["famille"] == f for e in bilan["episodes"])
        for f in {e["famille"] for e in bilan["episodes"]}
    )
    return bilan["moyenne"], -bilan["echecs"], pire_famille, bilan["progression_moyenne"], -bilan["couverture"]


def viable(bilan: dict) -> bool:
    return bilan["refus"] == 0 and bilan["latence_ms"]["p99"] < 200 and bilan["moyenne"] > 0


def evaluer(p: Politique, palier) -> dict:
    return mesurer(lambda: ReflexeVisuel(p), *palier)


def explorer(nombre: int, finalistes: int, graine: int, *, evolution: bool) -> dict:
    rng = random.Random(graine)
    grille, traces = {}, []
    observes = set()
    graines = [
        Politique(loi="directe"), Politique(), Politique(loi="predictive"),
        Politique(loi="hybride", identification="rapide", anticipation="vitesse"),
    ]
    for numero in range(nombre):
        parents = list(grille.values())
        p = graines[numero] if numero < len(graines) else echantillon(rng)
        if numero >= len(graines) and evolution and parents and numero % 4 != 0:
            p = recombiner(rng, [e["politique"] for e in parents])
        while p in observes:
            p = echantillon(rng)
        observes.add(p)
        bilan = evaluer(p, PALIERS["entrainement"])
        valide = viable(bilan)
        trace = {"id": identifiant(p), "politique": p, "entrainement": bilan, "valide": valide}
        traces.append(trace)
        if valide:
            cellule = (p.loi, p.anticipation, min(int(bilan["couverture"] * 4), 3))
            precedent = grille.get(cellule)
            if precedent is None or rang(bilan) > rang(precedent["entrainement"]):
                grille[cellule] = trace
    elites = sorted(grille.values(), key=lambda t: rang(t["entrainement"]), reverse=True)
    admis = sorted((t for t in traces if t["valide"]), key=lambda t: rang(t["entrainement"]), reverse=True)
    # Les deux méthodes reçoivent exactement le même quota de développement.
    # La diversité départage la sélection évolutive, le témoin suit son classement simple.
    ordre = list({t["id"]: t for t in (*elites, *admis)}.values()) if evolution else admis
    if len(ordre) < finalistes:
        raise RuntimeError("Nombre de candidats valides insuffisant pour exécuter une comparaison à budget égal.")
    retenus = ordre[:finalistes]
    for trace in retenus:
        trace["developpement"] = evaluer(trace["politique"], PALIERS["developpement"])
    gagnant = max((t for t in retenus if viable(t["developpement"])), key=lambda t: rang(t["developpement"]))
    return {
        "gagnant": gagnant["politique"], "evaluations": traces, "cellules": len(grille),
        "decisions_selection": sum(e["entrainement"]["decisions"] + e.get("developpement", {}).get("decisions", 0) for e in traces),
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidats", type=int, default=24)
    parser.add_argument("--finalistes", type=int, default=8)
    parser.add_argument("--graine", type=int, default=177)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    if not 4 <= args.finalistes <= args.candidats <= 192:
        parser.error("Prévoir de 4 à 192 candidats et au moins 4 finalistes.")
    debut = empreintes()
    experiences = {}
    for nom, evolution in (("evolution", True), ("aleatoire", False)):
        experiences[nom] = explorer(args.candidats, args.finalistes, args.graine, evolution=evolution)
        print(nom, asdict(experiences[nom]["gagnant"]), flush=True)
    assert experiences["evolution"]["decisions_selection"] == experiences["aleatoire"]["decisions_selection"]
    meilleur = experiences["evolution"]["gagnant"]
    controles = {
        "evolution": meilleur, "aleatoire": experiences["aleatoire"]["gagnant"],
        "reflexe_direct": Politique(loi="directe"), "reflexe_pd": Politique(),
    }
    if meilleur.loi in ("predictive", "hybride"):
        controles["sans_identification"] = replace(meilleur, identification="fixe")
        controles["sans_prediction"] = replace(meilleur, loi="pd")
    if meilleur.anticipation != "aucune":
        controles["sans_anticipation"] = replace(meilleur, anticipation="aucune")
    if meilleur.filtre != "brut":
        controles["sans_lissage"] = replace(meilleur, filtre="brut")

    # Les politiques et les ablations sont arrêtées avant toute lecture de la validation.
    palier_final = VALIDATION, GRAINES_FINALES, TOURS_COMPLETS
    validation = {"candidat_visuel_existant": mesurer(
        lambda: AgentCandidat(vision_reactive=True, navigation_visuelle=True), *palier_final,
    )}
    validation.update((nom, evaluer(p, palier_final)) for nom, p in controles.items())
    if empreintes() != debut:
        raise RuntimeError("Les fichiers de référence ont changé pendant l'expérience.")
    rapport = {
        "mode": "candidats_declaratifs", "graine_recherche": args.graine, "sources_sha256": debut,
        "candidats_par_methode": args.candidats, "finalistes_par_methode": args.finalistes,
        "configurations_arretees": {nom: asdict(p) for nom, p in controles.items()},
        "experiences": experiences, "validation_familles_exclues": validation,
    }
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2, default=asdict, allow_nan=False) + "\n", encoding="utf-8")
    for nom, mesures in validation.items():
        print(nom, round(mesures["moyenne"], 4), mesures["echecs"], mesures["refus"], flush=True)
    if any(m["refus"] for m in validation.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
