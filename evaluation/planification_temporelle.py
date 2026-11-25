"""Teste une planification temporelle commune à deux dynamiques natives Gymnasium."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from agent.dynamique_temporelle import PlanificateurTemporel, ecart


MONDES = ("MountainCarContinuous-v0", "Pendulum-v1")
GRAINES = (6187, 6197, 6221, 6229, 6247)
GRAINES_REPLICATION = (7013, 7019, 7027, 7039, 7043)
BUDGET = 200
OPERATIONS = {"myope": None, "pulses_aleatoires": 0, "horizon_8": 8, "horizon_80": 80}


def sensor(observation, tache):
    """Projette la coordonnée publique en une marque lumineuse subpixel."""
    if tache == "Pendulum-v1":
        position = (np.arctan2(observation[1], observation[0]) / (2 * np.pi) + .5) % 1
    else:
        position = (float(observation[0]) + 1.2) / 1.8
    image = np.zeros((3, 1025), dtype=np.uint8)
    cible = .5 if tache == "Pendulum-v1" else (0.45 + 1.2) / 1.8
    for i, value in enumerate((position, cible)):
        pos = float(np.clip(value * 1023, 0, 1023))
        indice = int(pos)
        reste = round(255 * (pos - indice))
        image[i, indice:indice + 2] = 255 - reste, reste
    return image


def centre(ligne):
    idx = np.flatnonzero(ligne)
    return float(idx @ ligne[idx]) / (255 * 1023)


def jouer(gym, tache, graine, horizon):
    env = gym.make(tache, max_episode_steps=BUDGET)
    cycle = tache == "Pendulum-v1"
    acteur = None if horizon is None else PlanificateurTemporel(graine, horizon, cycle)
    temps, grandeurs = [], []
    felicite = 0
    decisions_eloignement = 0
    recompense = 0.0
    succes = False
    try:
        obs, _ = env.reset(seed=graine)
        for _ in range(BUDGET):
            visuel = sensor(obs, tache)
            t = perf_counter()
            x, cible = (centre(visuel[i]) for i in range(2))
            e = ecart(cible, x, cycle)
            action = int(np.sign(e)) if acteur is None else acteur.step(x, cible)
            temps.append((perf_counter() - t) * 1000)
            decisions_eloignement += e * action < 0
            obs, r, arrive, tronque, _ = env.step(np.array([action * env.action_space.high[0]], dtype=np.float32))
            recompense += r
            grandeurs.append(abs(e))
            if cycle:
                stable = abs(np.arctan2(obs[1], obs[0])) < .18 and abs(obs[2]) < .6
                felicite = felicite + 1 if stable else 0
            succes = succes or bool(arrive) or felicite >= 10
            if arrive or tronque:
                break
    finally:
        env.close()
    return {
        "graine": graine, "reussite": succes, "recompense_native": recompense,
        "meilleure_distance_visuelle": min(grandeurs), "decisions": len(temps),
        "actions_opposees_au_but": decisions_eloignement,
        "latence_p99_ms": float(np.percentile(temps, 99)),
        "erreur_moyenne_prediction": fmean(acteur.erreurs) if acteur is not None and acteur.erreurs else None,
    }


def principal():
    import gymnasium as gym
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--replication", action="store_true")
    args = p.parse_args()
    graines = GRAINES_REPLICATION if args.replication else GRAINES
    r = {tache: {nom: [jouer(gym, tache, g, h) for g in graines] for nom, h in OPERATIONS.items()} for tache in MONDES}
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps({
        "version": gym.__version__, "resultats": r, "budget_max_decisions": BUDGET,
        "information_politique": "marque visuelle de position et marque du but, sans vitesse ni récompense",
        "transitions_simulees_par_plan": 12_960, "graines": graines,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for tache, mesures in r.items():
        for nom, e in mesures.items():
            print(tache, nom, sum(v["reussite"] for v in e), round(fmean(v["meilleure_distance_visuelle"] for v in e), 4))


if __name__ == "__main__":
    principal()
