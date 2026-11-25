"""Évaluation vectorisée de séquences légales sur plusieurs modèles plausibles."""

from __future__ import annotations

import numpy as np


def couts_terrain(modeles, plans, commandes, erreur, vitesse, precedentes, *, vitesse_cible=None):
    couts = []
    for modele in modeles:
        p = np.zeros((len(plans), 2))
        v = np.broadcast_to(vitesse, p.shape).copy()
        attente = list(precedentes)[-modele.retard:] if modele.retard else ()
        cout_min = np.full(len(plans), np.linalg.norm(erreur))
        for tour in range(plans.shape[1]):
            u = (np.broadcast_to(attente[tour], v.shape) if tour < len(attente)
                 else commandes[plans[:, tour - len(attente)]])
            x = np.column_stack((np.ones(len(plans)), u, v * 12)) if modele.inertiel else np.column_stack((np.ones(len(plans)), u))
            v = np.clip(x @ modele.poids, -.16, .16)
            p += v
            erreur_relative = erreur if vitesse_cible is None else erreur + (tour + 1) * vitesse_cible
            distance = np.linalg.norm(erreur_relative - p, axis=1)
            cout_min = np.minimum(cout_min, distance)
        couts.append(.30 * cout_min + .70 * distance + .52 * np.linalg.norm(v, axis=1))
    resultats = np.asarray(couts)
    return np.mean(resultats, axis=0) + .4 * np.std(resultats, axis=0)


def planifier_terrain(mode, modeles, commandes, erreur, vitesse, precedentes, rng):
    n = len(commandes)
    principal = modeles[0]
    if mode == "direct":
        horizon = 1
    else:
        horizon = min(8, principal.retard + (3 if principal.inertiel else 2)
                      + int(np.linalg.norm(erreur) > .20))
    vecteurs = np.asarray(commandes)
    plans = np.zeros((n * 2, horizon), dtype=np.int16)
    plans[:n, 0] = np.arange(n)
    plans[n:] = np.arange(n)[:, None]
    hypothese = tuple(modeles[:3] if mode == "robuste" else modeles[:1])
    base = couts_terrain(hypothese, plans, vecteurs, erreur, vitesse, precedentes)
    cout_par_action = np.minimum(base[:n], base[n:])
    if mode == "cem" and horizon > 1:
        probabilites = np.full((horizon, n), 1 / n)
        for _ in range(2):
            aleas = rng.random((28, horizon, 1))
            essais = (aleas > probabilites.cumsum(axis=1)[None, :, :-1]).sum(axis=2)
            scores = couts_terrain(hypothese, essais, vecteurs, erreur, vitesse, precedentes)
            np.minimum.at(cout_par_action, essais[:, 0], scores)
            elites = essais[np.argsort(scores)[:6]]
            probabilites = .8 * (elites[:, :, None] == np.arange(n)).mean(axis=0) + .2 / n
    return cout_par_action
