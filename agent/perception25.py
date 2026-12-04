"""Local visual evidence for game input, without whole-frame delta thresholds."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import hypot

import numpy as np
from PIL import Image, ImageDraw

from agent.phase21 import quadriller21

COLS25, ROWS25, TILE25 = 40, 25, 8
CARDINALES25 = {
    "ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1),
    "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1),
}
NOMS_AXES25 = {(-1, 0): "LEFT", (1, 0): "RIGHT", (0, -1): "UP", (0, 1): "DOWN"}


def axe25(dx, dy):
    if not dx and not dy:
        return None
    if abs(dx) >= 1.7 * abs(dy):
        return (1 if dx > 0 else -1, 0)
    if abs(dy) >= 1.7 * abs(dx):
        return (0, 1 if dy > 0 else -1)
    return None


@dataclass(frozen=True)
class Mouvement25:
    depart: tuple[float, float]
    arrivee: tuple[float, float]

    @property
    def vecteur(self):
        return tuple(b - a for a, b in zip(self.depart, self.arrivee))


@dataclass(frozen=True)
class Scene25:
    playfield_cells: int = 0
    hud_cells: int = 0
    camera: bool = False
    mouvements: tuple[Mouvement25, ...] = ()
    connue: bool = False

    @property
    def isole(self):
        return self.mouvements[0] if not self.camera and len(self.mouvements) == 1 else None

    def effet(self):
        n = self.playfield_cells
        if not self.connue:
            return "NOT OBSERVED"
        if n == 0:
            return "HUD ONLY (player stayed in place)" if self.hud_cells else "NO EFFECT (0 cells)"
        if n <= 16:
            if self.isole is not None:
                x, y = self.isole.vecteur
                return f"LOCAL MOVE ({n} cells, shift {x*999:+.0f},{y*999:+.0f})"
            return f"LOCAL MOVE ({n} cells, direction unverified)"
        return "ACTIVE MOTION" if n <= 200 else "BIG SHIFT / NEW SCREEN"


def composants25(tableau):
    restants = set(zip(*np.nonzero(tableau)))
    groupes = []
    while restants:
        pile = [restants.pop()]
        groupe = []
        while pile:
            r, c = pile.pop()
            groupe.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                voisin = r + dr, c + dc
                if voisin in restants:
                    restants.remove(voisin)
                    pile.append(voisin)
        groupes.append(groupe)
    return groupes


def _patch25(groupe, avant, apres, changement):
    rs, cs = zip(*groupe)
    y0, x0 = max(min(rs)*TILE25-4, 0), max(min(cs)*TILE25-4, 0)
    y1, x1 = (max(rs)+1)*TILE25+4, (max(cs)+1)*TILE25+4
    a, b = avant[y0:y1, x0:x1], apres[y0:y1, x0:x1]
    masque = changement[y0:y1, x0:x1]
    y, x = np.nonzero(masque)
    if len(x) < 3 or (~masque).sum() < 12:
        return None
    fond = np.median(a[~masque], axis=0)

    def mesure(img):
        valeurs = img[masque]
        poids = np.abs(valeurs-fond).max(axis=1)
        somme = max(float(poids.sum()), 1.)
        position = ((x0+float(x @ poids)/somme)/(COLS25*TILE25),
                    (y0+float(y @ poids)/somme)/(ROWS25*TILE25))
        return position, somme, valeurs[int(poids.argmax())]

    return mesure(a), mesure(b)


class Perception25:
    def __init__(self):
        self.avant = None
        self.indices_hud = np.zeros((ROWS25, COLS25), dtype=np.uint8)

    def voir(self, image, *, repos=False):
        taille = (COLS25*TILE25, ROWS25*TILE25)
        apres = np.asarray(image.resize(taille, Image.Resampling.BOX), dtype=np.int16)
        avant, self.avant = self.avant, apres
        if avant is None:
            return Scene25()
        ecart = np.abs(apres-avant).max(axis=2)
        cellules = ecart.reshape(ROWS25, TILE25, COLS25, TILE25)
        # With 64 samples, the two order statistics straddling the 95th percentile are 59 and 60.
        fortes = (cellules >= 18).sum(axis=(1, 3))
        modifiees = (cellules.sum(axis=(1, 3)) >= 6 * TILE25**2) | (fortes >= 5)
        for r, c in zip(*np.nonzero((fortes == 4) & ~modifiees)):
            valeurs = np.partition(cellules[r, :, c, :].ravel(), (59, 60))
            modifiees[r, c] = (3 * valeurs[59] + 17 * valeurs[60]) >= 20 * 18

        n = int(modifiees.sum())
        if n == 0:
            return Scene25(connue=True)
        if n > 200:
            # A large cut may also be a pan. Require a coherent translation to identify a pan.
            return Scene25(n, camera=self._translation(avant, apres), connue=True)

        mouvements, disparus, apparus = [], [], []
        masque_hud = np.zeros_like(modifiees)
        for groupe in composants25(modifiees):
            rs, cs = zip(*groupe)
            patch = _patch25(groupe, avant, apres, ecart >= 18)
            if patch is None:
                continue
            (p, poids0, rgb0), (q, poids1, rgb1) = patch
            translation = hypot(q[0]-p[0], q[1]-p[1])
            bord = max(rs) <= 3 or min(rs) >= ROWS25-4
            if poids0 < .22 * poids1:
                apparus.append((q, poids1, rgb1))
            elif poids1 < .22 * poids0:
                disparus.append((p, poids0, rgb0))
            elif translation >= .005:
                self.indices_hud[rs, cs] = 0
                mouvements.append(Mouvement25(p, q))
                continue
            if bord and len(groupe) <= 12 and (translation < .005 or min(poids0,poids1) < .22*max(poids0,poids1)):
                if repos:
                    self.indices_hud[rs, cs] = np.minimum(self.indices_hud[rs, cs], 4) + 1
                masque_hud[rs, cs] = self.indices_hud[rs, cs] >= 2

        for q, poids1, rgb1 in apparus:
            candidats = [(hypot(p[0]-q[0], p[1]-q[1]), i, p)
                         for i, (p, poids0, rgb0) in enumerate(disparus)
                         if .45 <= poids0/poids1 <= 2.2 and np.max(np.abs(rgb0-rgb1)) <= 35]
            if candidats:
                distance, i, p = min(candidats)
                if .004 <= distance <= .28:
                    disparus.pop(i)
                    mouvements.append(Mouvement25(p, q))
        for mobile in mouvements:
            for x, y in (mobile.depart, mobile.arrivee):
                r, c = min(ROWS25-1, int(y*ROWS25)), min(COLS25-1, int(x*COLS25))
                masque_hud[max(r-1, 0):r+2, max(c-1, 0):c+2] = False

        hud = int(masque_hud.sum())
        return Scene25(n-hud, hud, n-hud >= 32 and self._translation(avant, apres),
                       tuple(mouvements), True)

    @staticmethod
    def _translation(a, b):
        a = a[::4, ::4].mean(axis=-1)
        b = b[::4, ::4].mean(axis=-1)
        f = np.fft.rfft2(a-a.mean())
        g = np.fft.rfft2(b-b.mean())
        croix = g*f.conj()
        surface = np.fft.irfft2(croix/np.maximum(np.abs(croix), 1e-8), s=a.shape)
        y, x = np.unravel_index(surface.argmax(), surface.shape)
        return bool((x or y) and surface[y, x] >= .22)


class ControleurAxes25:
    """Require reciprocal causal evidence from the same isolated track."""
    def __init__(self):
        self.echantillons = defaultdict(lambda: deque(maxlen=12))
        self.dernier = None
        self.silence = 0.

    def voir(self, t, touche, scene, *, autonome=False, gravite=False, score_monte=False, repos=False):
        if (scene.camera or autonome or gravite or score_monte or len(scene.mouvements) > 1
                or (repos and scene.playfield_cells >= 2)):
            self.echantillons.clear()
            self.dernier = None
            self.silence = t+2.
            return
        mobile = scene.isole
        if (t < self.silence or touche not in CARDINALES25 or mobile is None
                or not 1 <= scene.playfield_cells <= 16):
            return
        sens = axe25(*mobile.vecteur)
        if sens is None:
            return
        if self.dernier is not None and hypot(*(a-b for a, b in zip(self.dernier, mobile.depart))) > .035:
            self.echantillons.clear()
        self.dernier = mobile.arrivee
        self.echantillons[touche].append(sens)

    def controles(self, t):
        if t < self.silence:
            return {}
        consensus = {}
        for cle, valeurs in self.echantillons.items():
            sens, nombre = Counter(valeurs).most_common(1)[0]
            if nombre >= 4 and nombre / len(valeurs) >= .85:
                consensus[cle] = sens
        preuves = {}
        for famille in (("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"), ("a", "d", "w", "s")):
            for a, b in (famille[:2], famille[2:]):
                x, y = consensus.get(a, (0, 0))
                if (x or y) and consensus.get(b) == (-x, -y) and (x, y) != CARDINALES25[a]:
                    preuves[a], preuves[b] = (x, y), (-x, -y)
        return preuves

    def texte(self, t):
        preuves = self.controles(t)
        return ", ".join(f"{cle}->{NOMS_AXES25[sens]} "
                         f"{'[INVERTED]' if tuple(-x for x in CARDINALES25[cle]) == sens else '[REMAPPED]'}"
                         for cle, sens in preuves.items())


def image25(image, cote, *, souris=False, cible=None):
    vue = image.copy()
    vue.thumbnail((cote, cote), Image.Resampling.BILINEAR)
    if not souris:
        return vue
    vue = quadriller21(vue)
    if cible is not None:
        x, y = (round(v*(n-1)/999) for v, n in zip(cible, vue.size))
        dessin = ImageDraw.Draw(vue)
        segments = ((x-6, y, x-2, y), (x+2, y, x+6, y),
                    (x, y-6, x, y-2), (x, y+2, x, y+6))
        for segment in segments:
            dessin.line(segment, fill=(0, 0, 0), width=3)
            dessin.line(segment, fill=(255, 255, 255), width=1)
    return vue
