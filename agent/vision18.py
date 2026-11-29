"""Phase 18 vision: one decode per tick, adaptive long side with hysteresis and clean 0..999 grounding."""
from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageDraw, ImageFilter


COTES18 = (576, 768, 1024)
QUALITE18 = 82
RAPIDE18 = .030
CALME18 = .004
PALIER18 = 5


def decoder18(jpeg):
    """The only JPEG decode of a tick. Every other view is derived from this RGB frame."""
    if not jpeg:
        return None
    try:
        with Image.open(io.BytesIO(jpeg)) as source:
            return source.convert("RGB")
    except (OSError, ValueError):
        return None


def miniature18(cadre):
    """Grey 64x40 view used for every motion measure."""
    return None if cadre is None else cadre.convert("L").resize((64, 40), Image.Resampling.BOX)


def fine18(cadre):
    """Grey 160x100 view, fine enough to tell where a small change happened."""
    return None if cadre is None else cadre.convert("L").resize((160, 100), Image.Resampling.BOX)


def masque18(avant, apres):
    """Where the scene changed between two fine views, widened by one pixel."""
    if avant is None or apres is None:
        return None
    return ImageChops.difference(avant, apres).point(lambda n: 255 if n > 18 else 0).filter(ImageFilter.MaxFilter(3))


def meme_endroit18(a, b, seuil=.8):
    """True when two change masks cover the same place: the input repeated one small change, it did not advance."""
    if a is None or b is None:
        return False
    union = ImageChops.lighter(a, b).histogram()[255]
    return union > 0 and ImageChops.darker(a, b).histogram()[255]/union >= seuil


class Regime18:
    """Actor image size from the visual regime, held until a different regime has lasted one second."""

    def __init__(self, pointeur):
        self.pointeur = bool(pointeur)
        self.cote = COTES18[-1]
        self.lisse = 0.
        self.candidat = None
        self.duree = 0
        self.bascules = 0

    def _cible(self, t, lisible):
        if lisible or t < 3. or self.lisse < (2*CALME18 if self.cote == 1024 else CALME18):
            return 1024
        if not self.pointeur and self.lisse >= (RAPIDE18*2/3 if self.cote == 576 else RAPIDE18):
            return 576
        return 768

    def observer(self, delta, t, *, lisible=False):
        """lisible forces the largest size at once: menus, shops, game over and turn-based scenes."""
        self.lisse = .7*self.lisse+.3*delta
        cible = self._cible(t, lisible)
        if cible == self.cote:
            self.candidat, self.duree = None, 0
        elif lisible and cible == 1024:
            self.cote, self.candidat, self.duree = cible, None, 0
            self.bascules += 1
        else:
            self.duree = self.duree+1 if cible == self.candidat else 1
            self.candidat = cible
            if self.duree >= PALIER18:
                self.cote, self.candidat, self.duree = cible, None, 0
                self.bascules += 1
        return self.cote


def cote_utile18(cote, natif):
    """A small native frame is sent as it is: enlarging it or resampling it by a few percent only blurs it."""
    return natif if natif <= 1.15*cote else cote


def rendre18(cadre, cote, *, grille=False, pointeur=None, precedent=None):
    """Actor view: Lanczos resize, optional 0..999 grid, high-visibility cursor and a faint motion cue."""
    largeur, hauteur = cadre.size
    cote = cote_utile18(cote, max(largeur, hauteur))
    ratio = cote/max(largeur, hauteur)
    taille = (max(1, round(largeur*ratio)), max(1, round(hauteur*ratio)))
    vue = cadre.copy() if taille == cadre.size else cadre.resize(taille, Image.Resampling.LANCZOS)
    if precedent is not None and precedent.size == cadre.size:
        # Same faint tint as the 11C view: at most 21 % opacity on the pixels that just changed.
        ancien = precedent if taille == cadre.size else precedent.resize(taille, Image.Resampling.LANCZOS)
        ecart = ImageChops.difference(vue, ancien).convert("L")
        if 0 < sum(ecart.histogram()[15:]) < .25*taille[0]*taille[1]:
            vue.paste((255, 212, 80), mask=ecart.point(lambda n: min(54, max(0, n-14)*2)))
    if grille or pointeur is not None:
        w, h = taille
        traits = ImageDraw.Draw(vue, "RGBA")
        if grille:
            for repere in (*range(0, 1000, 100), 999):
                x, y = round((w-1)*repere/999), round((h-1)*repere/999)
                traits.line((x, 0, x, h-1), fill=(237, 248, 255, 51))
                traits.line((0, y, w-1, y), fill=(237, 248, 255, 51))
                traits.text((min(x+2, w-23), 2), str(repere), fill="white", stroke_width=1, stroke_fill="black")
                traits.text((2, min(y+2, h-12)), str(repere), fill="white", stroke_width=1, stroke_fill="black")
        if pointeur is not None:
            x = round(min(1., max(0., pointeur[0]/max(1, largeur-1)))*(w-1))
            y = round(min(1., max(0., pointeur[1]/max(1, hauteur-1)))*(h-1))
            bras = max(8, cote//64)
            for couleur, epaisseur in (("black", 5), ("white", 2)):
                traits.line((x-bras, y, x+bras, y), fill=couleur, width=epaisseur)
                traits.line((x, y-bras, x, y+bras), fill=couleur, width=epaisseur)
    return vue


def encoder18(vue, qualite=QUALITE18):
    tampon = io.BytesIO()
    vue.save(tampon, format="JPEG", quality=qualite)
    return tampon.getvalue()


def bandes18(cadre, part=.12):
    """Top and bottom HUD bands at native resolution, stacked in one image for the coach."""
    largeur, hauteur = cadre.size
    bande = max(1, round(part*hauteur))
    planche = Image.new("RGB", (largeur, 2*bande))
    planche.paste(cadre.crop((0, 0, largeur, bande)), (0, 0))
    planche.paste(cadre.crop((0, hauteur-bande, largeur, hauteur)), (0, bande))
    return planche
