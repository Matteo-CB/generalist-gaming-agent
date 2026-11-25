"""Comparaison appariée GameDojo sur mécaniques de combat réservées."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random
from statistics import fmean, median

from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase7 import AgentPhase7
from evaluation.phase6_combat import episode


DEVELOPPEMENT = ("terraria/king_slime", "2d/needle_warden")
CONFIRMATION = ("kirby/whispy_woods", "kirby/kracko", "kirby/king_dedede")
GRAINES_DEV = (14717, 14723, 14731)
GRAINES_CONF = (15121, 15131, 15137, 15139)
CRITERES = {
    "score": "fraction native des dégâts au boss, bornée par le juge de chaque jeu",
    "echec_complet": "aucun dégât",
    "progression_minimale_usuelle": .04,
    "regression_maximale_par_cas": .05,
    "faux_repli": "aucune commande refusée",
    "budget_identique": True,
}


def intervalle_paire(diff):
    rng = Random(20261125)
    simulations = sorted(fmean(rng.choices(diff, k=len(diff))) for _ in range(2000))
    return [simulations[50], simulations[1949]]


def evaluer(bossbench, familles, graines, budget, variantes):
    resultats = {}
    for n, construire in variantes.items():
        episodes = [episode(bossbench, f, g, n, construire, budget) for f in familles for g in graines]
        scores = [e["degats"] for e in episodes]
        resultats[n] = {"moyenne": fmean(scores), "mediane": median(scores),
                        "victoires": sum(e["victoire"] for e in episodes), "echecs_complets": scores.count(0.),
                        "refus": sum(e["refus"] for e in episodes), "episodes": episodes}
        print(n, [round(e["degats"], 4) for e in episodes], flush=True)
    for n, v in resultats.items():
        if n != "tir_constant" and "tir_constant" in resultats:
            temoin = resultats["tir_constant"]["episodes"]
            diff = [a["degats"] - b["degats"] for a, b in zip(v["episodes"], temoin, strict=True)]
            v["gain_vs_tir_constant"] = fmean(diff)
            v["ic95_paire_episodes"] = intervalle_paire(diff)
            v["gain_par_cas"] = {f: fmean(d for e, d in zip(v["episodes"], diff, strict=True) if e["famille"] == f)
                                  for f in familles}
    return resultats


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gamedojo", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path)
    p.add_argument("--budget", type=int, default=220)
    p.add_argument("--confirmation", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.gamedojo.resolve(strict=True) / "environments" / "games" / "prototype"))
    import bossbench

    familles, graines = (CONFIRMATION, GRAINES_CONF) if a.confirmation else (DEVELOPPEMENT, GRAINES_DEV)
    variantes = {"hasard": None, "tir_constant": None, "phase6": AgentPhase6,
                 "phase7": AgentPhase7, "visuel": lambda: AgentPhase7(combat="visuel"),
                 "adaptatif": lambda: AgentPhase7(combat="adaptatif")}
    doc = {"mode": "GameDojo natif, 200 ms par paquet, calcul entre les pas", "budget": a.budget,
           "familles": familles, "graines": graines, "criteres": CRITERES,
           "resultats": evaluer(bossbench, familles, graines, a.budget, variantes)}
    a.sortie.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    principal()
