"""Planification par identification causale sur une coordonnée visuelle."""

from __future__ import annotations

import numpy as np


def ecart(a, b, cycle):
    d = a - b
    return (d + .5) % 1 - .5 if cycle else d


class PlanificateurTemporel:
    def __init__(self, graine, horizon: int, cyclique: bool):
        self.alea = np.random.default_rng(graine)
        self.horizon, self.cyclique = horizon, cyclique
        self.a = self.plan = 0
        self.compteur = 0
        self.vue = self.vitesse = None
        self.gramme = np.eye(9) * .016
        self.reponse = np.zeros(9)
        self.sauts = 0
        self.garde = 0
        self.erreurs = []
        self.parametres = np.zeros(9)

    @staticmethod
    def variables(x, vitesse, a):
        a = np.broadcast_to(a, np.shape(x))
        return np.stack((
            a, 32 * vitesse, np.ones_like(x), x - .5,
            np.sin(2 * np.pi * x), np.cos(2 * np.pi * x),
            np.sin(4 * np.pi * x), np.cos(4 * np.pi * x), a * (x - .5),
        ), axis=-1)

    def _observer(self, x):
        vitesse = 0.0 if self.vue is None else ecart(x, self.vue, self.cyclique)
        if self.vitesse is not None:
            signal = self.variables(self.vue, self.vitesse, self.a)
            if self.compteur >= 22:
                self.erreurs.append(abs(float(signal @ self.parametres) / 32 - vitesse))
            self.gramme *= .997
            self.reponse *= .997
            self.gramme += np.outer(signal, signal)
            self.reponse += signal * vitesse * 32
        self.vue, self.vitesse = x, vitesse
        return vitesse

    def _proposer(self, x, v, cible):
        self.parametres = np.linalg.solve(self.gramme + np.eye(9) * .001, self.reponse)
        intervalle = 4 if self.horizon <= 12 else 8
        blocs = self.horizon // intervalle
        taille = 12_960 // self.horizon - 2
        plans = self.alea.integers(-1, 2, size=(taille, blocs))
        plans[0] = 1
        plans[1] = -1
        plans[2] = 0
        p, v = np.full(taille + 2, x), np.full(taille + 2, v)
        mouvement_initial = int(np.sign(v[0]) or self.a or 1)
        distance = np.abs(ecart(p, cible, self.cyclique))
        meilleur = distance.copy()
        for tour in range(self.horizon):
            a = np.r_[plans[:, tour // intervalle], np.sign(v[-2:]) * (1, -1)]
            v = np.clip(self.variables(p, v, a) @ self.parametres / 32, -.11, .11)
            avance = p + v
            if self.cyclique:
                p = avance % 1.0
            else:
                p = np.clip(avance, 0.0, 1.0)
                v = np.where(p == avance, v, 0)
            distance = np.abs(ecart(p, cible, self.cyclique))
            meilleur = np.minimum(meilleur, distance)
        choix = int(np.argmin(.75 * meilleur + .25 * distance))
        if choix >= len(plans):
            return mouvement_initial * (1 if choix == len(plans) else -1)
        return int(plans[choix, 0])

    def step(self, x: float, cible: float):
        v = self._observer(x)
        if self.garde == 0:
            if self.horizon == 0 or self.compteur < 28:
                self.plan = int(self.alea.choice((-1, 1)))
                self.garde = int(self.alea.integers(6, 14))
            else:
                self.plan = self._proposer(x, v, cible)
                self.garde = 4
                self.sauts += 1
        self.garde -= 1
        self.compteur += 1
        self.a = self.plan
        return self.a
