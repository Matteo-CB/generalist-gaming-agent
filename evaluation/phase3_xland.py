"""Mesure les ablations de mémoire sur des familles XLand natives."""

from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from agent.competences_spatiales import AgentSpatial
from agent.competences_visuelles import AgentCompetences, Vue
from entrainement.shinka_phase2 import AMORCE
from evaluation.competences_xland import Cas, TUILES


BUDGET = 240
GRAINES = (8209, 8219, 8221, 8231, 8233)
DEV = (
    Cas("MiniGrid-DoorKey-6x6", "but", 7081, 120),
    Cas("MiniGrid-UnlockPickUp", "ramasser", 7103, 120),
    Cas("MiniGrid-MemoryS8", "paire", 7109, 120),
)
FAMILLES = (
    ("MiniGrid-FourRooms", "but"), ("MiniGrid-LockedRoom", "but"),
    ("MiniGrid-BlockedUnlockPickUp", "ramasser"), ("MiniGrid-MemoryS16", "paire"),
)
VALIDATION = tuple(Cas(monde, objectif, graine, BUDGET) for monde, objectif in FAMILLES for graine in GRAINES)
ARBRE = ["priorite", "paire", *AMORCE[1:]]
PROGRAMME = ["priorite", "paire", "but", "porte", "cle", "abri", "obstacle", "objet", "frontiere"]


@lru_cache(maxsize=15)
def creer(monde, limite):
    import jax
    import xminigrid

    env, params = xminigrid.make(monde, max_steps=limite)
    return params, jax.jit(env.reset), jax.jit(env.step)


def jouer(c, fabrique):
    import jax

    params, reset, step = creer(c.monde, c.budget)
    t = reset(params, jax.random.key(c.graine))
    agent = fabrique(c.graine)
    latences, progression, actions = [], 0., []
    for _ in range(c.budget):
        observation = np.asarray(t.observation)
        vue = Vue(tuple(tuple((TUILES[int(k)], int(v)) for k, v in ligne) for ligne in observation), c.objectif)
        t0 = perf_counter()
        action = agent.step(vue)
        latences.append((perf_counter() - t0) * 1000)
        if type(action) is not int or not 0 <= action < 6:
            raise ValueError("Commande hors du jeu public.")
        actions.append(action)
        t = step(params, t, action)
        progression += float(t.reward)
        if bool(t.last()):
            break
    return {
        "monde": c.monde, "graine": c.graine, "score": progression, "decisions": len(actions),
        "reussite": progression > 0,
        "diagnostic": "reussite" if progression > 0 else "choix_terminal_sans_recompense" if len(actions) < c.budget
        else "plafond_atteint",
        "cases_observees": len(getattr(agent, "carte", {})), "capacites_observees": getattr(agent, "apprentissages", 0),
        "boucles": len(actions) - len(getattr(agent, "vues", {})) if hasattr(agent, "vues") else None,
        "interactions": {str(a): actions.count(a) for a in (3, 4, 5)},
        "p99_ms": float(np.percentile(latences, 99)),
        "diagnostics_experts": dict(getattr(agent, "diagnostics", {})),
    }


def evaluer(fabrique, cas):
    e = [jouer(c, fabrique) for c in cas]
    return {"moyenne": fmean(v["score"] for v in e), "reussites": sum(v["reussite"] for v in e), "episodes": e}


class Hasard:
    def __init__(self, graine):
        self.rng = random.Random(graine)

    def step(self, _):
        return self.rng.randrange(6)


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--developpement", action="store_true")
    p.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    cas = DEV if a.developpement else VALIDATION
    variantes = {
        "hasard": Hasard,
        "phase2": lambda _: AgentCompetences(AMORCE),
        "frontieres": lambda _: AgentSpatial(AMORCE, indice=False),
        "indice": lambda _: AgentSpatial(ARBRE, frontiere=False),
        "combinaison": lambda _: AgentSpatial(PROGRAMME, experts=True),
    }
    r = {}
    for nom, f in variantes.items():
        r[nom] = evaluer(f, cas)
        print(nom, r[nom]["reussites"], len(cas), round(r[nom]["moyenne"], 4), flush=True)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(json.dumps({
        "interface": "timestep.observation natif, sans etat prive", "budget_max": max(c.budget for c in cas),
        "cas": [vars(c) for c in cas], "resultats": r,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
