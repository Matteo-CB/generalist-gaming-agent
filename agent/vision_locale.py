"""Perception rapide pour le pointage et les déplacements discrets."""

from __future__ import annotations

import io
from collections import deque

import numpy as np
from PIL import Image


PAS_PAR_TOUCHE = {
    "ArrowRight": (1, 0), "ArrowDown": (0, 1), "ArrowLeft": (-1, 0), "ArrowUp": (0, -1),
}


def _miniature_rgb(jpeg: bytes, limite: int) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            image.draft("RGB", (limite, limite))
            image.thumbnail((limite, limite))
            return np.asarray(image.convert("RGB"), dtype=np.int16)
    except (OSError, ValueError):
        return None


def cible_saillante(jpeg: bytes, largeur: int, hauteur: int) -> tuple[int, int] | None:
    """Retourne le centre d'une forme compacte si elle se détache nettement du fond."""
    pixels = _miniature_rgb(jpeg, 96)
    if pixels is None:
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


class NavigationVisuelle:
    """Estime les pas à partir des images et cherche des cases encore inexplorées."""

    def __init__(self) -> None:
        self.position = (0, 0)
        self.visites = {self.position}
        self.obstacles: set[tuple[tuple[int, int], str]] = set()
        self.attente: tuple[np.ndarray, str] | None = None

    def interrompre(self) -> None:
        self.attente = None

    def reinitialiser(self) -> None:
        self.position = (0, 0)
        self.visites = {self.position}
        self.obstacles.clear()
        self.interrompre()

    def choisir(self, jpeg: bytes, action_confirmee: bool) -> str | None:
        image = _miniature_rgb(jpeg, 80)
        if image is None or min(image.shape[:2]) < 24:
            self.interrompre()
            return None
        # Les indicateurs en pied d'écran peuvent changer sans déplacement.
        image = image[:image.shape[0] * 93 // 100]
        direction = None
        if self.attente is not None and action_confirmee:
            precedente, direction = self.attente
            if precedente.shape == image.shape:
                changements = np.max(np.abs(image - precedente), axis=2) >= 35
                if changements.mean() >= .18:
                    self.reinitialiser()
                elif changements.sum() >= 10:
                    self.position = self._voisin(self.position, direction)
                    self.visites.add(self.position)
                else:
                    self.obstacles.add((self.position, direction))
            else:
                self.reinitialiser()
        if len(self.visites) >= 256:
            self.reinitialiser()

        ordre = tuple(PAS_PAR_TOUCHE)
        if direction is not None:
            indice = ordre.index(direction)
            ordre = ordre[indice:] + ordre[:indice]
        touche = self._chercher_frontiere(ordre)
        self.attente = image, touche
        return touche

    @staticmethod
    def _voisin(position: tuple[int, int], touche: str) -> tuple[int, int]:
        dx, dy = PAS_PAR_TOUCHE[touche]
        return position[0] + dx, position[1] + dy

    def _chercher_frontiere(self, ordre: tuple[str, ...]) -> str:
        file = deque([(self.position, None)])
        vus = {self.position}
        while file and len(vus) <= 150:
            position, premier_pas = file.popleft()
            for touche in ordre:
                if (position, touche) in self.obstacles:
                    continue
                voisin = self._voisin(position, touche)
                if voisin in vus:
                    continue
                pas = premier_pas or touche
                if voisin not in self.visites:
                    return pas
                file.append((voisin, pas))
                vus.add(voisin)
        # Une carte pleine ou incohérente ne doit pas immobiliser l'agent.
        self.reinitialiser()
        return ordre[0]
