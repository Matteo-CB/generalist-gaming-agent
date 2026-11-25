"""Identifie l'effet des commandes sur des pistes visuelles à délai inconnu."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EstimationCausale:
    inertiel: bool
    retard: int
    nombre: int = 0
    test: deque = field(default_factory=lambda: deque(maxlen=10))

    def __post_init__(self):
        dim = 5 if self.inertiel else 3
        self.poids = np.zeros((dim, 2))
        self.cov = np.eye(dim) * 10

    def entree(self, vitesse, commande):
        values = (1., *commande)
        return np.array((*values, *(np.asarray(vitesse) * 12))) if self.inertiel else np.array(values)

    def predire(self, vitesse, commande):
        return self.entree(vitesse, commande) @ self.poids

    def ajouter(self, vitesse, commande, delta, *, reserve):
        x = self.entree(vitesse, commande)
        erreur = delta - x @ self.poids
        self.nombre += 1
        if reserve:
            self.test.append((float(np.linalg.norm(erreur)), float(np.linalg.norm(delta))))
            return
        projection = self.cov @ x
        gain = projection / (.992 + x @ projection)
        self.poids += np.outer(gain, erreur)
        self.cov = (self.cov - np.outer(gain, projection)) / .992

    def qualite(self):
        if len(self.test) < 3 or self.nombre < 13:
            return None
        erreur, moteur = np.asarray(self.test).mean(axis=0)
        influence = float(np.linalg.norm(self.poids[1:3]))
        penalite = .0012 * self.inertiel + .00035 * self.retard
        return float(moteur - erreur - penalite), float(erreur), influence


class BanqueCausale:
    def __init__(self, *, inertie=True, retard=True, estimation=EstimationCausale):
        self.candidats = {}
        self.vitesses = {}
        self.commandes = deque([(0., 0.)] * 3, maxlen=3)
        self.instant = 0
        self.inertie = inertie
        self.retard = retard
        self.estimation = estimation
        self.transitions = deque(maxlen=160)

    def ajouter(self, suivi, commande, *, contigu):
        self.instant += 1
        self.commandes.append(commande if contigu else (0., 0.))
        vitesses = {i: np.asarray(suivi.deltas(p)) for i, p in suivi.pistes.items() if p.observations >= 2}
        self.candidats = {i: v for i, v in self.candidats.items() if i in suivi.pistes}
        if contigu:
            reserve = self.instant % 4 == 0
            for i, delta in vitesses.items():
                if i not in self.vitesses or np.linalg.norm(delta) > .16:
                    continue
                if i not in self.candidats:
                    self.candidats[i] = [
                        self.estimation(inertiel, retard)
                        for inertiel in ((False, True) if self.inertie else (False,))
                        for retard in range(3 if self.retard else 1)
                    ]
                for modele in self.candidats[i]:
                    modele.ajouter(self.vitesses[i], self.commandes[-1 - modele.retard], delta, reserve=reserve)
                self.transitions.append((i, tuple(self.vitesses[i]), tuple(delta), tuple(self.commandes), reserve))
        else:
            self.commandes.clear()
            self.commandes.extend([(0., 0.)] * 3)
        self.vitesses = vitesses

    def identifier(self, exclure=None):
        options = []
        for i, candidats in self.candidats.items():
            if i == exclure:
                continue
            for modele in candidats:
                q = modele.qualite()
                if q is None:
                    continue
                gain, erreur, influence = q
                if gain > .0018 and influence > .006 and erreur <= .025:
                    options.append((gain, i, modele, erreur))
        return max(options, key=lambda r: r[0]) if options else None
