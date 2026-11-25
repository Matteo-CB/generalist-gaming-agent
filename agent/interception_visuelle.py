"""Suivi d'objets depuis les pixels et planification d'une interception."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np


@dataclass(frozen=True)
class ObjetVisuel:
    x: float
    y: float
    largeur: float
    hauteur: float
    taille: int


def objets_visuels(image):
    """Composantes du premier plan avec un fond estimé sur la capture."""
    h, w = image.shape[:2]
    if min(h, w) < 64:
        return ()
    echantillon = image[::3, ::3].reshape(-1, 3) // 32
    classes = echantillon @ np.array((64, 8, 1))
    code = int(np.bincount(classes, minlength=512).argmax())
    fond = np.array((code // 64, code // 8 % 8, code % 8)) * 32 + 16
    masque = np.max(np.abs(image - fond), axis=2) > 48
    if masque.mean() > .38:
        return ()
    restant = set(zip(*np.nonzero(masque)))
    objets = []
    while restant:
        premier = restant.pop()
        file = [premier]
        min_y = max_y = premier[0]
        min_x = max_x = premier[1]
        for y, x in file:
            min_y, max_y = min(min_y, y), max(max_y, y)
            min_x, max_x = min(min_x, x), max(max_x, x)
            for p in ((y, x + 1), (y, x - 1), (y + 1, x), (y - 1, x)):
                if p in restant:
                    restant.remove(p)
                    file.append(p)
        if len(file) >= 3:
            objets.append(ObjetVisuel(
                float(min_x + max_x) / (2 * w), float(min_y + max_y) / (2 * h),
                float(max_x - min_x + 1) / w, float(max_y - min_y + 1) / h, len(file),
            ))
    return tuple(sorted(objets, key=lambda o: (o.y, o.x)))


@dataclass(frozen=True)
class Interception:
    direction: int
    impact_s: float | None
    erreur: float
    cible_x: float


class SuiviInterception:
    def __init__(self, *, anticiper=True, apprendre=True):
        self.anticiper = anticiper
        self.apprendre = apprendre
        self.balle = self.raquette = self.temps = None
        self.vitesse = (0., 0.)
        self.vues_mobiles = 0
        self.impulsion = .08
        self.marge_gauche, self.marge_droite = 0., 1.

    def observer(self, image, t, derniere_direction=0):
        h, w = image.shape[:2]
        objets = objets_visuels(image)
        raquettes = [
            o for o in objets if .62 < o.y < .985 and .06 <= o.largeur <= .38
            and o.hauteur < .05 and o.largeur * w >= 3.4 * o.hauteur * h
        ]
        if not raquettes:
            return None
        raquette = max(raquettes, key=lambda o: (o.y, o.taille))
        dt = t - self.temps if self.temps is not None else 0.
        vx, vy = self.vitesse
        if not 0 < dt <= .5:
            self.vues_mobiles = 0
            self.balle = None
            vx = vy = 0.
        if self.apprendre and self.raquette and 0 < dt <= .5 and derniere_direction:
            effet = (raquette.x - self.raquette.x) * derniere_direction
            if .015 < effet < .40:
                self.impulsion = .67 * self.impulsion + .33 * effet
        candidats = [
            o for o in objets if .013 < o.x < .988 and .12 < o.y <= raquette.y + .025
            and o.largeur <= .077 and o.hauteur <= .075
            and .53 <= o.largeur * w / (o.hauteur * h) <= 1.85
        ]
        if not candidats:
            return None
        if self.balle:
            def distance(o):
                return hypot(o.x - (self.balle.x + vx * dt), o.y - (self.balle.y + vy * dt))
            balle = min(candidats, key=distance)
            if distance(balle) > min(.38, .07 + dt * 1.1):
                return None
            nvx, nvy = (balle.x - self.balle.x) / dt, (balle.y - self.balle.y) / dt
            if hypot(nvx, nvy) >= .012:
                self.vues_mobiles += 1
            vx, vy = nvx, nvy
        else:
            balle = max(candidats, key=lambda o: (o.y, o.taille))
        self.balle, self.raquette, self.temps = balle, raquette, t
        self.vitesse = vx, vy
        x = balle.x
        impact = None
        if self.anticiper and self.vues_mobiles >= 2 and vy > .07:
            delai = (raquette.y - raquette.hauteur / 2 - balle.y) / vy
            if 0 < delai <= 1.35:
                impact = delai
                largeur = self.marge_droite - self.marge_gauche
                rebond = (x + vx * impact - self.marge_gauche) % (2 * largeur)
                x = self.marge_gauche + min(rebond, 2 * largeur - rebond)
        ecart_x = x - raquette.x
        marge = max(.012, min(.38 * raquette.largeur, .48 * self.impulsion))
        direction = int(ecart_x > marge) - int(ecart_x < -marge)
        return Interception(direction, impact, abs(ecart_x), x)
