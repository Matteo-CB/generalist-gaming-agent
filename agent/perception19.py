"""Phase 19 CPU perception: moving bodies with their velocity, and the likeness of a frame to the opening screen."""
from __future__ import annotations

import math

import numpy as np


SEUIL19 = 22
AIRE_MIN19 = 3
MAX_OBJETS19 = 3
LARGEUR19, HAUTEUR19 = 80, 50


def gris19(cadre):
    """Grey 80x50 array of an RGB frame, the grid every motion measure of this module uses."""
    if cadre is None:
        return None
    return np.asarray(cadre.convert("L").resize((LARGEUR19, HAUTEUR19)), dtype=np.int16)


def dilater19(masque):
    """One-cell 3x3 dilation: the vacated and the newly covered strips of one moving body become one region."""
    sortie = masque.copy()
    sortie[1:, :] |= masque[:-1, :]
    sortie[:-1, :] |= masque[1:, :]
    ligne = sortie.copy()
    sortie[:, 1:] |= ligne[:, :-1]
    sortie[:, :-1] |= ligne[:, 1:]
    return sortie


def composantes19(masque):
    """4-connected components of a boolean mask as (area, centre x, centre y), largest first."""
    vus = np.zeros_like(masque, dtype=bool)
    h, w = masque.shape
    sortie = []
    for y0, x0 in zip(*np.nonzero(masque)):
        if vus[y0, x0]:
            continue
        pile, points = [(y0, x0)], []
        vus[y0, x0] = True
        while pile:
            y, x = pile.pop()
            points.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y+dy, x+dx
                if 0 <= ny < h and 0 <= nx < w and masque[ny, nx] and not vus[ny, nx]:
                    vus[ny, nx] = True
                    pile.append((ny, nx))
        if len(points) >= AIRE_MIN19:
            ys, xs = zip(*points)
            sortie.append((len(points), sum(xs)/len(xs), sum(ys)/len(ys)))
    return sorted(sortie, reverse=True)


class Mouvement19:
    """Bodies that changed between two consecutive frames, matched to the previous ones for a velocity."""

    def __init__(self):
        self.avant = None
        self.t = None
        self.objets = []

    def observer(self, cadre, t):
        gris = gris19(cadre)
        if gris is None:
            return self.objets
        avant, t_avant = self.avant, self.t
        self.avant, self.t = gris, t
        if avant is None or avant.shape != gris.shape or t_avant is None or t <= t_avant:
            self.objets = []
            return self.objets
        masque = np.abs(gris-avant) > SEUIL19
        # A full-screen change is a cut or a scroll, not a set of moving bodies.
        if masque.mean() > .35:
            self.objets = []
            return self.objets
        dt = t-t_avant
        nouveaux = []
        for aire, x, y in composantes19(dilater19(masque))[:MAX_OBJETS19]:
            proche = min(self.objets, key=lambda o: math.hypot(o["x"]-x, o["y"]-y), default=None)
            vx = vy = None
            if proche is not None and math.hypot(proche["x"]-x, proche["y"]-y) <= 12:
                vx, vy = (x-proche["x"])/dt, (y-proche["y"])/dt
            nouveaux.append({"x": x, "y": y, "aire": aire, "vx": vx, "vy": vy})
        self.objets = nouveaux
        return self.objets

    def texte(self):
        """One prompt line on the 0..999 grid, velocities in grid units per second."""
        if not self.objets:
            return ""
        morceaux = []
        for o in self.objets:
            x, y = round(999*o["x"]/(LARGEUR19-1)), round(999*o["y"]/(HAUTEUR19-1))
            partie = f"({x},{y}) {100*o['aire']/(LARGEUR19*HAUTEUR19):.1f}%"
            if o["vx"] is not None and (o["vx"] or o["vy"]):
                vx, vy = round(999*o["vx"]/(LARGEUR19-1)), round(999*o["vy"]/(HAUTEUR19-1))
                partie += f" v={vx:+d},{vy:+d}/s"
            morceaux.append(partie)
        return "MOTION: "+"; ".join(morceaux)


def ressemblance19(a, b):
    """Share of the 80x50 grid where two grey frames agree within the motion threshold."""
    if a is None or b is None or a.shape != b.shape:
        return 0.
    return float((np.abs(a-b) <= SEUIL19).mean())
