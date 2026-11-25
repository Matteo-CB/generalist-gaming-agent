"""Repérage rapide d'une cible visuelle pour un contrôle direct au pointeur."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def cible_saillante(jpeg: bytes, largeur: int, hauteur: int) -> tuple[int, int] | None:
    """Retourne le centre d'une forme compacte si elle se détache nettement du fond."""
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            image.draft("RGB", (96, 96))
            image.thumbnail((96, 96))
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    except (OSError, ValueError):
        return None

    lignes, colonnes = pixels.shape[:2]
    if min(lignes, colonnes) < 24:
        return None
    fond = np.median(pixels.reshape(-1, 3), axis=0)
    masque = np.max(np.abs(pixels - fond), axis=2) >= 55
    marge_x, marge_y = max(1, colonnes // 20), max(1, lignes // 20)
    masque[:marge_y, :] = False
    masque[-marge_y:, :] = False
    masque[:, :marge_x] = False
    masque[:, -marge_x:] = False
    if not 12 <= masque.sum() <= lignes * colonnes * .36:
        return None

    regions = []
    for y, x in np.argwhere(masque).tolist():
        if not masque[y, x]:
            continue
        pile = [(y, x)]
        masque[y, x] = False
        points = []
        while pile:
            yy, xx = pile.pop()
            points.append((yy, xx))
            # La bordure vide garantit que les voisins restent dans l'image.
            for ny, nx in ((yy - 1, xx), (yy + 1, xx), (yy, xx - 1), (yy, xx + 1)):
                if masque[ny, nx]:
                    masque[ny, nx] = False
                    pile.append((ny, nx))
        surface = len(points)
        if surface < 12:
            continue
        ys, xs = zip(*points)
        l, h = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        remplissage = surface / (l * h)
        compacite = min(l, h) / max(l, h)
        if remplissage < .45 or compacite < .45 or surface > lignes * colonnes * .18:
            continue
        regions.append((surface * compacite * remplissage, sum(xs) / surface, sum(ys) / surface))

    regions.sort(reverse=True)
    if not regions or (len(regions) > 1 and regions[0][0] < 1.3 * regions[1][0]):
        return None
    _, x, y = regions[0]
    return min(largeur - 1, int((x + .5) * largeur / colonnes)), min(hauteur - 1, int((y + .5) * hauteur / lignes))
