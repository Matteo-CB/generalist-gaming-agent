"""Rôles visuels à partir des pistes, du contraste et des indices sémantiques."""

from __future__ import annotations

import re
from colorsys import rgb_to_hsv
from dataclasses import dataclass
from math import hypot

import numpy as np


TEINTES_SCENE = {
    "red": 0., "orange": .08, "yellow": .16, "gold": .13, "green": .33,
    "lime": .25, "cyan": .50, "blue": .62, "purple": .74, "magenta": .84, "pink": .91,
}


@dataclass(frozen=True)
class EntiteScene:
    id: int
    x: float
    y: float
    dx: float
    dy: float
    aire: int
    teinte: float
    saturation: float
    confiance: float


def indice_teinte(brief):
    mots = re.findall(r"[a-z]+", brief.casefold())
    teintes = [(i, t) for i, t in enumerate(mots) if t in TEINTES_SCENE]
    if len(teintes) == 1:
        return TEINTES_SCENE[teintes[0][1]]
    references = [i for i, t in enumerate(mots) if t in {"target", "goal", "destination", "reach", "finish"}]
    if teintes and references:
        meilleur = min(teintes, key=lambda p: min(abs(p[0] - j) for j in references))
        return TEINTES_SCENE[meilleur[1]]
    return None


class SceneCausale:
    def __init__(self):
        self.entites = {}
        self.cible = None
        self.precedente = None
        self.confiance = 0.
        self.mode = "ambigu"

    def observer(self, image, suivi):
        h, w = image.shape[:2]
        echantillon = image[::5, ::5].reshape(-1, 3) // 32
        fond = np.bincount(echantillon @ np.array((64, 8, 1))).argmax()
        fond = np.array((fond // 64, fond // 8 % 8, fond % 8)) * 32 + 16
        scene = {}
        for i, p in suivi.pistes.items():
            o = p.objet
            x1, y1 = max(0, round((o.x - o.largeur / 2) * w)), max(0, round((o.y - o.hauteur / 2) * h))
            x2, y2 = min(w, round((o.x + o.largeur / 2) * w) + 1), min(h, round((o.y + o.hauteur / 2) * h) + 1)
            pixels = image[y1:y2, x1:x2].reshape(-1, 3)
            objets = pixels[np.max(np.abs(pixels - fond), axis=1) > 48]
            if not len(objets):
                continue
            couleur = np.median(objets, axis=0) / 255
            teinte, saturation, _ = rgb_to_hsv(*couleur)
            dx, dy = suivi.deltas(p)
            scene[i] = EntiteScene(i, o.x, o.y, dx, dy, o.taille, teinte, saturation, min(1., p.observations / 5))
        self.entites = scene

    def designer(self, suivi, teinte, controle, indice_visuel=None):
        candidats = []
        for i, e in self.entites.items():
            o = suivi.pistes[i].objet
            if (i == controle or e.confiance < .4 or not .055 < e.y < .95
                    or not .02 < e.x < .98 or o.largeur > .33 or o.hauteur > .34 or e.aire < 9):
                continue
            vitesse = hypot(e.dx, e.dy)
            if vitesse > .031:
                continue
            couleur = abs(e.teinte - teinte) if teinte is not None else .5
            couleur = min(couleur, 1 - couleur)
            correspondance = teinte is not None and couleur <= .095 and e.saturation >= .40
            score = e.aire ** .63 * (1. - min(.65, vitesse * 17))
            if correspondance:
                score *= 4.
            elif teinte is not None:
                score *= .43
            if indice_visuel is not None:
                ecart = hypot(e.x - indice_visuel[0], e.y - indice_visuel[1])
                if ecart <= .075:
                    score *= 5
            if i == self.cible:
                score *= 1.12
            candidats.append((score, i, correspondance))
        candidats.sort(reverse=True)
        self.mode = "ambigu"
        if not candidats:
            return None
        premier, i, couleur = candidats[0]
        second = candidats[1][0] if len(candidats) > 1 else 0.
        if teinte is not None and not couleur and indice_visuel is None:
            return None
        if not couleur and indice_visuel is None and len(candidats) > 12:
            return None
        if len(candidats) > 1 and premier < (1.26 if couleur else 1.58) * second:
            return None
        e = self.entites[i]
        # La salience seule doit isoler une cible suffisamment distincte de l'arrière-plan.
        if not couleur and indice_visuel is None and (len(self.entites) < 3 or e.aire < 24):
            return None
        self.precedente, self.cible = self.cible, i
        self.confiance = 1. - second / max(premier, 1.)
        self.mode = "teinte" if couleur else "designation" if indice_visuel is not None else "saillance"
        return suivi.pistes[i]
