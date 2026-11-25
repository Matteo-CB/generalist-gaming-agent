"""Évaluation native XLand-MiniGrid à partir des seules observations documentées."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from statistics import fmean
from time import perf_counter

import numpy as np

from agent.competences_visuelles import AgentCompetences, Vue


TUILES = (
    "vide", "sol", "mur", "balle", "carre", "pyramide", "but", "cle",
    "verrouillee", "fermee", "ouverte", "hexagone", "etoile",
)


@dataclass(frozen=True)
class Cas:
    monde: str
    objectif: str
    graine: int
    budget: int


ENTRAINEMENT = (
    Cas("MiniGrid-Empty-5x5", "but", 311, 80), Cas("MiniGrid-DoorKey-5x5", "but", 317, 80),
    Cas("MiniGrid-DoorKey-5x5", "but", 331, 80),
)
DEVELOPPEMENT = (
    Cas("MiniGrid-Unlock", "ouverte", 443, 120),
    Cas("MiniGrid-UnlockPickUp", "ramasser", 449, 120),
)
VALIDATION = (
    *(Cas("MiniGrid-BlockedUnlockPickUp", "ramasser", g, 180) for g in (2609, 2617, 2621, 2633, 2647)),
    *(Cas("MiniGrid-FourRooms", "but", g, 180) for g in (2657, 2659, 2663, 2671, 2677)),
)


@lru_cache(maxsize=12)
def _creer(monde):
    import jax
    import xminigrid

    env, params = xminigrid.make(monde)
    return params, jax.jit(env.reset), jax.jit(env.step)


def jouer(fabrique, cas):
    import jax

    params, reset, step = _creer(cas.monde)
    t = reset(params, jax.random.key(cas.graine))
    agent = fabrique()
    durees, reward = [], 0.0
    for _ in range(cas.budget):
        observation = np.asarray(t.observation)
        grille = tuple(tuple((TUILES[int(kind)], int(teinte)) for kind, teinte in r) for r in observation)
        debut = perf_counter()
        action = agent.step(Vue(grille, cas.objectif))
        durees.append((perf_counter() - debut) * 1000)
        if type(action) is not int or not 0 <= action <= 5:
            raise ValueError("Le contrôleur a émis une action non autorisée.")
        t = step(params, t, action)
        reward += float(t.reward)
        if bool(t.last()):
            break
    return {
        "monde": cas.monde, "graine": cas.graine, "recompense": reward,
        "reussite": reward > 0, "decisions": len(durees),
        "competences_apprises": getattr(agent, "apprentissages", 0),
        "latence_p99_ms": float(np.percentile(durees, 99)),
    }


def evaluer(arbre, cas=ENTRAINEMENT, *, memoire=True, apprentissage=True):
    episodes = [jouer(lambda: AgentCompetences(arbre, memoire=memoire, apprentissage=apprentissage), e) for e in cas]
    return {
        "score": fmean(e["recompense"] for e in episodes), "reussites": sum(e["reussite"] for e in episodes),
        "decisions": sum(e["decisions"] for e in episodes), "episodes": episodes,
    }
