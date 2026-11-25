"""Ablations de planification sur repères simplifiés et rendus RGB natifs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from agent.arbitrage_experts import Arbitre, Proposition
from agent.dynamique_temporelle import PlanificateurTemporel, ecart
from agent.perception_dynamique import levier_et_verticale, mobile_et_fanion
from agent.planification_multihorizon import BUDGET_TRANSITIONS, ObjectifTemporel, PlanificateurMultiHorizon
from evaluation.planification_temporelle import centre, sensor


MONDES = {
    "MountainCarContinuous-v0": (False, ObjectifTemporel(.03, 1), mobile_et_fanion),
    "Pendulum-v1": (True, ObjectifTemporel(.18 / (2 * np.pi), 10), levier_et_verticale),
}
DEVELOPPEMENT = (9059, 9067, 9091)
VALIDATION = (9293, 9311, 9319, 9337, 9349, 9371)
LIMITE = 220
ABLATIONS = {
    "adaptatif_seul": {"stabiliser": False},
    "adaptatif": {},
    "adaptatif_cem": {"optimiseur": "cem"},
    "adaptatif_pondere": {"optimiseur": "pondere"},
    "combinaison": {"optimiseur": "cem"},
}
REFS = {"hasard": 0, "phase2_8": 8, "phase2_80": 80}
RGB_VARIANTES = ("hasard", "phase2_8", "phase2_80", "adaptatif", "adaptatif_cem", "combinaison")
CONTROLES_FIXES = {
    "cem_fixe_8": {"optimiseur": "cem", "horizon": 8},
    "cem_fixe_80": {"optimiseur": "cem", "horizon": 80},
}


def acteur(nom, graine, cyclique, objectif):
    if nom in REFS:
        return PlanificateurTemporel(graine, REFS[nom], cyclique)
    configuration = ABLATIONS[nom] if nom in ABLATIONS else CONTROLES_FIXES[nom]
    return PlanificateurMultiHorizon(graine, cyclique, objectif, **configuration)


def _reflexe(acteur_local, position, cible, cyclique):
    vitesse = acteur_local.vitesse or 0
    signal = .9 * ecart(cible, position, cyclique) - 9 * vitesse
    sens = float(acteur_local.parametres[0])
    return int(np.sign(signal) * (1 if sens >= 0 else -1)) if abs(signal) > .003 else 0


def jouer(gym, monde, graine, nom, rgb=False):
    cyclique, objectif, lecteur = MONDES[monde]
    env = gym.make(monde, max_episode_steps=LIMITE, render_mode="rgb_array" if rgb else None)
    politique = acteur(nom, graine, cyclique, objectif)
    arbitre = Arbitre((-1, 0, 1)) if nom == "combinaison" else None
    distance, duree, erreurs_capteur = [], [], []
    pertes = tenu = tenue_max = 0
    recompense = 0.
    succes = False
    try:
        obs, _ = env.reset(seed=graine)
        for frame in range(LIMITE):
            t0 = perf_counter()
            if rgb:
                observation = lecteur(env.render())
            else:
                projection = sensor(obs, monde)
                observation = centre(projection[0]), centre(projection[1])
            if observation is None:
                pertes += 1
                politique.vue = politique.vitesse = None
                politique.garde = politique.a = 0
                commande = 0
            else:
                x, cible = observation
                if rgb:
                    projection = sensor(obs, monde)
                    erreurs_capteur.append(abs(ecart(x, centre(projection[0]), cyclique)))
                ec = abs(ecart(cible, x, cyclique))
                distance.append(ec)
                commande = politique.step(x, cible)
                if arbitre is not None:
                    stabiliser = objectif.maintien > 1 and ec < 2.4 * objectif.tolerance and politique.compteur >= 28
                    p = arbitre.choisir((
                        Proposition("planification", commande, .72, frame, 0),
                        Proposition("reflexe", _reflexe(politique, x, cible, cyclique),
                                    .92 if stabiliser else .30, frame, 0),
                    ), frame)
                    commande = p.action
                    politique.a = commande
            duree.append((perf_counter() - t0) * 1000)
            obs, r, fin, tronque, _ = env.step(np.array([commande * env.action_space.high[0]], dtype=np.float32))
            recompense += r
            if cyclique:
                stable = abs(np.arctan2(obs[1], obs[0])) < .18 and abs(obs[2]) < .6
                tenu = tenu + 1 if stable else 0
                tenue_max = max(tenue_max, tenu)
            succes = bool(fin) or tenue_max >= objectif.maintien
            if succes or tronque:
                break
    finally:
        env.close()
    if succes:
        diagnostic = "reussite"
    elif pertes > .1 * len(duree):
        diagnostic = "localisation_incomplete"
    elif distance and min(distance) <= objectif.tolerance and objectif.maintien > 1:
        diagnostic = "cible_approchee_mais_instable"
    else:
        diagnostic = "cible_hors_trajectoire"
    return {
        "graine": graine, "reussite": succes, "score_natif": recompense, "decisions": len(duree),
        "distance_visuelle_min": min(distance, default=None), "tenue_max": tenue_max,
        "images_sans_localisation": pertes, "diagnostic": diagnostic,
        "erreur_capteur_moyenne": fmean(erreurs_capteur) if erreurs_capteur else None,
        "p99_ms_numpy_et_capture": float(np.percentile(duree, 99)),
        "transitions": getattr(politique, "transitions", politique.sauts * BUDGET_TRANSITIONS),
        "planifications": politique.sauts, "horizons": dict(getattr(politique, "choix", {})),
        "responsabilites": dict(arbitre.selections) if arbitre else {},
    }


def principal():
    import gymnasium as gym
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", required=True, type=Path)
    p.add_argument("--rgb", action="store_true")
    p.add_argument("--developpement", action="store_true")
    p.add_argument("--controles-fixes", action="store_true", help="Compare CEM avec deux horizons imposés.")
    a = p.parse_args()
    graines = DEVELOPPEMENT if a.developpement else VALIDATION
    noms = RGB_VARIANTES if a.rgb else (*REFS, *ABLATIONS)
    if a.controles_fixes:
        noms = tuple(CONTROLES_FIXES)
    r = {}
    for monde in MONDES:
        r[monde] = {}
        for nom in noms:
            episodes = [jouer(gym, monde, g, nom, a.rgb) for g in graines]
            r[monde][nom] = episodes
            print(monde, nom, sum(e["reussite"] for e in episodes), len(episodes), flush=True)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(json.dumps({
        "modalite": "RGB natif" if a.rgb else "positions projetees", "graines": graines,
        "budget_decisions": LIMITE, "transitions_par_plan": BUDGET_TRANSITIONS, "resultats": r,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
