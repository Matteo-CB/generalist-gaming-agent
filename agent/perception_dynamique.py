"""Mesures à partir du rendu RGB complet, avec un bref visuel explicite."""

from __future__ import annotations

import numpy as np


def _intervalles(indices):
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def mobile_et_fanion(image):
    """Repère une masse sombre et un repère jaune dans le champ entier."""
    hauteur, largeur = image.shape[:2]
    r, g, b = np.moveaxis(image[::2, ::2], -1, 0)
    jaune = (r > 150) & (g > 145) & (b < 80)
    _, x = np.nonzero(jaune)
    if len(x) < 8:
        return None
    cible = x.min() * 2 / largeur
    masses = ((r < 65) & (g < 65) & (b < 65)).sum(axis=0)
    groupes = [i for i in _intervalles(np.flatnonzero(masses >= max(3, hauteur // 83))) if len(i) >= 5]
    if not groupes:
        return None
    mobile = max(groupes, key=lambda i: (len(i), int(masses[i].sum())))
    return float((mobile[0] + mobile[-1]) / largeur), float(cible)


def levier_et_verticale(image):
    """Mesure l'orientation d'un levier rouge autour de son pivot central."""
    hauteur, largeur = image.shape[:2]
    r, g, b = np.moveaxis(image[::2, ::2].astype(np.int16), -1, 0)
    rouge = (r >= 145) & (r - g >= 74) & (np.abs(g - b) < 25)
    y, x = np.nonzero(rouge)
    if len(x) < 20:
        return None
    dx, dy = x * 2 - largeur / 2, y * 2 - hauteur / 2
    rayon = np.hypot(dx, dy)
    indices = rayon > min(largeur, hauteur) * .14
    if not indices.any():
        return None
    angle = np.arctan2(-dx[indices].mean(), -dy[indices].mean())
    return float((.5 + angle / (2 * np.pi)) % 1), .5
