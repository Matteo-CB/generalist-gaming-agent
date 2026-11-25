"""MPC multi-horizon sur un modèle de transition appris pendant l'épisode."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from agent.dynamique_temporelle import PlanificateurTemporel, ecart


BUDGET_TRANSITIONS = 12_960
COMMANDES = np.array((-1, 0, 1))


@dataclass(frozen=True)
class ObjectifTemporel:
    tolerance: float = .03
    maintien: int = 1


@dataclass(frozen=True)
class Prevision:
    action: int
    distance_min: float
    erreur_terminale: float
    stabilite: int


class PlanificateurMultiHorizon(PlanificateurTemporel):
    def __init__(self, graine, cyclique, objectif, *, horizon=0, optimiseur="tirage", stabiliser=True):
        super().__init__(graine, 8, cyclique)
        if horizon not in (0, 8, 80) or optimiseur not in ("tirage", "cem", "pondere"):
            raise ValueError("Configuration de planification hors du périmètre.")
        self.horizon_fixe = horizon
        self.objectif = objectif
        self.optimiseur = optimiseur
        self.stabiliser = stabiliser
        self.choix: Counter[str] = Counter()
        self.transitions = 0

    def _simuler(self, x, v, cible, h, plans, period, proche):
        n = len(plans)
        p, vit = np.full(n, x), np.full(n, v)
        meilleur = np.full(n, abs(ecart(x, cible, self.cyclique)))
        serie, tenue = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        for t in range(h):
            u = plans[:, t // period].copy()
            u[-2:] = np.sign(vit[-2:]) * (1, -1)
            vit = np.clip(self.variables(p, vit, u) @ self.parametres / 32, -.11, .11)
            avance = p + vit
            if self.cyclique:
                p = avance % 1.0
            else:
                p = np.clip(avance, 0.0, 1.0)
                vit = np.where(p == avance, vit, 0.0)
            erreur = np.abs(ecart(p, cible, self.cyclique))
            meilleur = np.minimum(meilleur, erreur)
            stable = (erreur <= self.objectif.tolerance) & (np.abs(vit) <= self.objectif.tolerance / 5)
            serie = np.where(stable, serie + 1, 0)
            tenue = np.maximum(tenue, serie)
        self.transitions += n * h
        cout = .75 * meilleur + .25 * erreur
        if proche and self.stabiliser and self.objectif.maintien > 1:
            cout = .30 * meilleur + .70 * erreur + 1.6 * np.abs(vit)
            cout -= self.objectif.tolerance * .45 * np.minimum(tenue, self.objectif.maintien)
        return cout, meilleur, erreur, tenue

    def _prospecter(self, x, v, cible, h, quantite, proche):
        periode = 4 if h == 8 else 8
        blocs = h // periode
        tailles = (quantite,) if self.optimiseur == "tirage" else (quantite // 2, quantite - quantite // 2)
        probabilites = np.full((blocs, 3), 1 / 3)
        gagnant, meilleur_score = None, float("inf")
        deplacement = int(np.sign(v) or self.a or 1)
        for i, taille in enumerate(tailles):
            aleas = self.alea.random((taille, blocs, 1))
            plans = COMMANDES[(aleas > probabilites.cumsum(axis=1)[None, :, :2]).sum(axis=2)]
            plans[:3] = COMMANDES[:, None]
            plans[3, :], plans[4, :] = deplacement, -deplacement
            # Quelques trajectoires de retournement déterministes sont disponibles pour chaque optimiseur.
            plans[5:7, :blocs // 2] = np.array((-1, 1))[:, None]
            plans[5:7, blocs // 2:] = np.array((1, -1))[:, None]
            plans[-2], plans[-1] = deplacement, -deplacement
            couts, minimum, finale, tenue = self._simuler(x, v, cible, h, plans, periode, proche)
            meilleur = int(np.argmin(couts))
            if couts[meilleur] < meilleur_score:
                meilleur_score = float(couts[meilleur])
                gagnant = Prevision(int(plans[meilleur, 0]), float(minimum[meilleur]), float(finale[meilleur]), int(tenue[meilleur]))
            if i + 1 == len(tailles):
                continue
            if self.optimiseur == "cem":
                k = max(5, taille // 8)
                indices = np.argpartition(couts, k - 1)[:k]
                frequences = (plans[indices, :, None] == COMMANDES).mean(axis=0)
            else:
                echelle = max(float(np.percentile(couts, 25) - couts[meilleur]), .004)
                poids = np.exp(-(couts - couts[meilleur]) / echelle)
                frequences = np.average(plans[:, :, None] == COMMANDES, weights=poids, axis=0)
            probabilites = .82 * frequences + .18 / 3
        return gagnant

    def _proposer(self, x, v, cible):
        self.parametres = np.linalg.solve(self.gramme + np.eye(9) * .001, self.reponse)
        distance = abs(ecart(x, cible, self.cyclique))
        proche = distance <= 3 * self.objectif.tolerance
        if self.horizon_fixe:
            h = self.horizon_fixe
            prevision = self._prospecter(x, v, cible, h, BUDGET_TRANSITIONS // h, proche)
        else:
            courte = self._prospecter(x, v, cible, 8, 620, proche)
            longue = self._prospecter(x, v, cible, 80, 100, proche)
            avantage = courte.distance_min - longue.distance_min
            erreur_modele = np.median(self.erreurs[-12:]) if self.erreurs else 0
            seuil = max(self.objectif.tolerance * .45, 2 * erreur_modele)
            stabilisation = proche and self.stabiliser and self.objectif.maintien > 1
            local_suffisant = courte.distance_min <= self.objectif.tolerance or avantage <= seuil
            h, prevision = (8, courte) if stabilisation or local_suffisant else (80, longue)
        self.choix[str(h)] += 1
        return prevision.action

    def observation_perdue(self):
        """Évite d'ajuster les transitions sur deux images séparées par un trou."""
        self.vue = self.vitesse = None
        self.garde = 0
        self.a = 0
