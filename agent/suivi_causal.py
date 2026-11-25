"""Association temporelle légère d'objets depuis les rendus visibles."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from agent.interception_visuelle import ObjetVisuel, objets_visuels


@dataclass(frozen=True)
class PisteCausale:
    identifiant: int
    objet: ObjetVisuel
    dx: float = 0.
    dy: float = 0.
    observations: int = 1


class SuiviCausal:
    def __init__(self, *, compenser=True):
        self.pistes: dict[int, PisteCausale] = {}
        self.compteur = 0
        self.compenser = compenser
        self.camera = 0., 0.

    def observer(self, image) -> dict[int, PisteCausale]:
        objets = sorted(objets_visuels(image), key=lambda o: o.taille, reverse=True)[:36]
        options = []
        for identifiant, piste in self.pistes.items():
            a = piste.objet
            for indice, b in enumerate(objets):
                ratio = b.taille / a.taille
                if not .52 <= ratio <= 1.92:
                    continue
                cout = hypot(b.x - a.x - .45 * piste.dx, b.y - a.y - .45 * piste.dy)
                cout += abs(a.largeur - b.largeur) + abs(a.hauteur - b.hauteur)
                if cout < .145:
                    options.append((cout, identifiant, indice))
        nouvelle, pris, mouvements = {}, set(), []
        for _, identifiant, indice in sorted(options):
            if identifiant in nouvelle or indice in pris:
                continue
            piste, objet = self.pistes[identifiant], objets[indice]
            dx, dy = objet.x - piste.objet.x, objet.y - piste.objet.y
            nouvelle[identifiant] = PisteCausale(identifiant, objet, dx, dy, piste.observations + 1)
            mouvements.append((dx, dy))
            pris.add(indice)
        self.camera = 0., 0.
        if self.compenser and len(mouvements) >= 4:
            mediane = np.median(mouvements, axis=0)
            if np.mean(np.linalg.norm(np.asarray(mouvements) - mediane, axis=1) <= .009) >= .55:
                self.camera = float(mediane[0]), float(mediane[1])
        for i, o in enumerate(objets):
            if i not in pris:
                self.compteur += 1
                nouvelle[self.compteur] = PisteCausale(self.compteur, o)
        self.pistes = nouvelle
        return nouvelle

    def deltas(self, piste: PisteCausale) -> tuple[float, float]:
        return piste.dx - self.camera[0], piste.dy - self.camera[1]


def occupation(piste, dimensions):
    h, w = dimensions
    return piste.objet.taille / max(piste.objet.largeur * piste.objet.hauteur * h * w, 1.)
