"""Validation appariée de la planification de dépendances dans XLand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.affordances_spatiales import AgentAffordances
from agent.competences_spatiales import AgentSpatial
from entrainement.shinka_phase2 import AMORCE
from evaluation.competences_xland import Cas
from evaluation.phase3_xland import Hasard, evaluer


FAMILLES = (
    ("MiniGrid-FourRooms", "but"),
    ("MiniGrid-LockedRoom", "but"),
    ("MiniGrid-UnlockPickUp", "ramasser"),
    ("MiniGrid-BlockedUnlockPickUp", "ramasser"),
    ("MiniGrid-MemoryS16", "paire"),
)


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--graines", nargs="+", type=int, default=(8501, 8521, 8537, 8543, 8563))
    p.add_argument("--budget", type=int, default=320)
    a = p.parse_args()
    cas = tuple(Cas(monde, objectif, graine, a.budget) for monde, objectif in FAMILLES for graine in a.graines)
    variantes = {
        "hasard": Hasard,
        "memoire_phase3": lambda _: AgentSpatial(AMORCE),
        "sans_depot_planifie": lambda _: AgentAffordances(AMORCE, depot_planifie=False),
        "sans_retour_objectif": lambda _: AgentAffordances(AMORCE, retour_objectif=False),
        "dependances": lambda _: AgentAffordances(AMORCE),
    }
    resultats = {}
    for nom, construire in variantes.items():
        o = resultats[nom] = evaluer(construire, cas)
        print(nom, o["reussites"], len(cas), round(o["moyenne"], 4), flush=True)
    a.sortie.write_text(json.dumps({
        "interface": "observation native XLand de l'agent",
        "budgets_decisions": a.budget, "graines": a.graines, "resultats": resultats,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
