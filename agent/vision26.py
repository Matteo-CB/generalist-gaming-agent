"""Phase 26 hot lane: deterministic perception of every frame, in a few milliseconds and without a model.

One frame goes through a reduced decode, a camera estimate, a camera-compensated difference laid on a 40x25
grid, a colour segmentation and an identity tracker. All of it reads the raw frame; what is drawn for the
model is drawn on a copy, afterwards. Nothing here knows a game: every threshold is a share of the frame, a
count of frames or a physical bound of the 20 frames-per-second clock.
"""
from __future__ import annotations

import io
import math
import os
from collections import deque
from dataclasses import dataclass, field

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
    cv2.setNumThreads(4)
except Exception:                                   # the fallbacks below keep every function alive without it
    cv2 = None


COLS26, ROWS26 = 40, 25          # the localized grid laid on the game area
HUD26 = 3                        # cells of the peripheral band where a HUD usually sits (12 % of the rows)
SIM_DT26 = .05                   # seconds of game time between two frames of obs.frames
DT_MIN26, DT_MAX26 = .033, .25   # bounds of the time step given to the filters
DT_PURGE26 = .35                 # a longer gap: the velocities are not trusted any more
COTE_ANALYSE26 = 400             # long side, in pixels, of the frame the hot lane works on
UNIFORME26 = 2.                  # spatial variance under which a border line is letterboxing
ROI_COTE26, ROI_GAIN26 = .2, .15  # a crop keeps this share of each side and removes at least this share
ROI_MARGE26 = .02                # share of the frame left around the game area
SEUIL26 = 18                     # grey-level change of a pixel that moved
CELLULE26 = .03                  # share of moved pixels that marks a cell
RUPTURE26 = .25                  # share of marked cells that is a new scene
REPONSE26 = .18                  # phase correlation response under which there is no camera motion
DECALAGE26 = 45.                 # pixels of the native frame the camera may move in one frame
RECOUVREMENT26 = .40             # share of the inner field that must overlap after registration
ACCORD26 = .75                   # share of the non-background pixels that must agree once registered
FOND26 = .08                     # a colour covering this share of the game area is background
AIRE_MIN26 = 24                  # square pixels of the native frame under which a blob is noise
AIRE_MAX26 = .25                 # share of the game area over which a blob is scenery
TOP26 = 24                       # blobs kept per frame, largest first
BRUIT26 = 64                     # more raw blobs than this: the mask is opened first
PERDU26 = 6                      # frames a track coasts without a detection (300 ms)
AGE_STABLE26 = 3                 # frames after which a track may be shown or targeted
COULEUR26 = 40                   # colour distance (0-255, per channel maximum) still the same object
CONTACT26 = 12.                  # native pixels edge to edge that count as a contact
MARQUES26 = 12                   # set-of-mark labels at most
ENTITES26 = 8                    # entities described to the model at most

NOMS_COULEURS26 = (("red", (220, 50, 50)), ("orange", (240, 140, 40)), ("yellow", (235, 220, 60)),
                   ("green", (60, 200, 80)), ("cyan", (70, 210, 230)), ("blue", (60, 100, 230)),
                   ("purple", (150, 80, 210)), ("pink", (240, 130, 190)), ("brown", (140, 95, 55)),
                   ("white", (240, 240, 240)), ("gray", (128, 128, 128)), ("black", (20, 20, 20)))


def nom_couleur26(rgb):
    r, g, b = (float(v) for v in rgb)
    haut, bas = max(r, g, b), min(r, g, b)
    if haut-bas < 28:                               # no hue: a grey level
        return "white" if haut > 190 else "black" if haut < 60 else "gray"
    return min(NOMS_COULEURS26[:9], key=lambda c: (c[1][0]-r)**2+(c[1][1]-g)**2+(c[1][2]-b)**2)[0]


def decoder26(jpeg, reduction=1):
    """RGB array of an encoded frame, decoded directly at 1/reduction of its size (1, 2, 4 or 8)."""
    if cv2 is not None:
        drapeau = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                   8: cv2.IMREAD_REDUCED_COLOR_8}[reduction]
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), drapeau)
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.open(io.BytesIO(jpeg))
    voulu = (-(-image.width//reduction), -(-image.height//reduction))
    if reduction > 1:
        image.draft("RGB", voulu)
    image = image.convert("RGB")
    if image.size != voulu:
        image = image.resize(voulu, Image.Resampling.BOX)
    return np.asarray(image)


def reduction26(largeur, hauteur):
    cote = max(largeur, hauteur)
    return 8 if cote >= 8*COTE_ANALYSE26 else 4 if cote >= 3*COTE_ANALYSE26 else 2 if cote >= 1.5*COTE_ANALYSE26 else 1


# ---- one coordinate system ----

class CoordMapper26:
    """Native pixels <-> pixels of the cropped game area <-> the 0..1000 normalized square <-> analysis pixels.

    Every conversion of the agent goes through this object, so a click, a mark and a track agree to a pixel."""

    def __init__(self, largeur, hauteur, reduction=1):
        self.largeur, self.hauteur, self.reduction = int(largeur), int(hauteur), int(reduction)
        self.roi = (0, 0, self.largeur, self.hauteur)             # x0, y0, x1, y1 in native pixels

    def rogner(self, roi):
        x0, y0, x1, y1 = (int(round(v)) for v in roi)
        x0, y0 = max(0, min(self.largeur-1, x0)), max(0, min(self.hauteur-1, y0))
        self.roi = (x0, y0, max(x0+1, min(self.largeur, x1)), max(y0+1, min(self.hauteur, y1)))

    @property
    def taille(self):
        return self.roi[2]-self.roi[0], self.roi[3]-self.roi[1]

    def natif_vers_rogne(self, x, y):
        return x-self.roi[0], y-self.roi[1]

    def rogne_vers_natif(self, x, y):
        return x+self.roi[0], y+self.roi[1]

    def natif_vers_norme(self, x, y):
        l, h = self.taille
        return (x-self.roi[0])*1000./max(1, l-1), (y-self.roi[1])*1000./max(1, h-1)

    def norme_vers_natif(self, x, y):
        l, h = self.taille
        return self.roi[0]+x*max(1, l-1)/1000., self.roi[1]+y*max(1, h-1)/1000.

    def natif_vers_grille(self, x, y):
        """The 0-999 integer grid of the command language, over the game area."""
        l, h = self.taille
        return (max(0, min(999, int(round((x-self.roi[0])*999./max(1, l-1))))),
                max(0, min(999, int(round((y-self.roi[1])*999./max(1, h-1))))))

    def grille_vers_natif(self, x, y):
        l, h = self.taille
        return (max(0, min(self.largeur-1, int(round(self.roi[0]+x*(max(1, l)-1)/999.)))),
                max(0, min(self.hauteur-1, int(round(self.roi[1]+y*(max(1, h)-1)/999.)))))

    def analyse_vers_natif(self, x, y):
        k = self.reduction
        return (x+.5)*k-.5, (y+.5)*k-.5

    def natif_vers_analyse(self, x, y):
        k = self.reduction
        return (x+.5)/k-.5, (y+.5)/k-.5

    def analyse_vers_grille(self, x, y):
        return self.natif_vers_grille(*self.analyse_vers_natif(x, y))

    def roi_analyse(self):
        k = self.reduction
        x0, y0, x1, y1 = self.roi
        return x0//k, y0//k, max(x0//k+1, -(-x1//k)), max(y0//k+1, -(-y1//k))


def bandes26(rgb):
    """Box (x0, y0, x1, y1), in pixels of `rgb`, left once the spatially uniform border lines are removed.

    A line is letterboxing when its own pixels are one colour (spatial variance under 2.0) and that colour is
    the colour of the frame's edge; a line with text, a bar or an icon never is. None: the frame is blank."""

    def uniformes(lignes):
        """Lines read from the edge inward, one at a time: a frame without borders costs one line."""
        n, reference = 0, None
        for i in range(len(lignes)):
            ligne = lignes[i]
            if int(ligne.max())-int(ligne.min()) > 40 or int(
                    (ligne.max(axis=0).astype(np.int16)-ligne.min(axis=0)).max()) > 8:
                break                               # a range of 8 levels bounds the variance well above 2.0
            ligne = ligne.astype(np.float32)
            moyenne = ligne.mean(axis=0)
            if ligne.var(axis=0).max() >= UNIFORME26 or (
                    reference is not None and np.abs(moyenne-reference).max() >= UNIFORME26):
                break
            reference = moyenne if reference is None else reference
            n += 1
        return n

    h, l = rgb.shape[:2]
    haut = uniformes(rgb)
    if haut >= h:
        return None
    bas = uniformes(rgb[::-1])
    milieu = rgb[haut:h-bas].transpose(1, 0, 2)
    gauche = uniformes(milieu)
    droite = uniformes(milieu[::-1])
    return gauche, haut, l-droite, h-bas


class Roi26:
    """The game area inside the page. It is cut on uniform borders only and, once a game shows, only grows."""

    def __init__(self, mapper):
        self.mapper, self.boite = mapper, None

    def evaluer(self, rgb):
        """Read the borders of an analysis frame; returns True when the game area changed."""
        boite = bandes26(rgb)
        if boite is None:
            return False
        k = self.mapper.reduction
        x0, y0, x1, y1 = (v*k for v in boite)
        l, h = self.mapper.largeur, self.mapper.hauteur
        mx, my = round(ROI_MARGE26*l), round(ROI_MARGE26*h)
        x0, y0, x1, y1 = max(0, x0-mx), max(0, y0-my), min(l, x1+mx), min(h, y1+my)
        if self.boite is not None:
            a = self.boite
            x0, y0, x1, y1 = min(a[0], x0), min(a[1], y0), max(a[2], x1), max(a[3], y1)
        if (x0, y0, x1, y1) == self.boite:
            return False
        self.boite = (x0, y0, x1, y1)
        avant = self.mapper.roi
        if x1-x0 < ROI_COTE26*l or y1-y0 < ROI_COTE26*h or (x1-x0)*(y1-y0) > (1-ROI_GAIN26)*l*h:
            self.mapper.rogner((0, 0, l, h))
        else:
            self.mapper.rogner(self.boite)
        return self.mapper.roi != avant


# ---- camera ----

_HANNING26 = {}


def _hanning26(forme):
    if forme not in _HANNING26:
        if cv2 is not None:
            _HANNING26[forme] = cv2.createHanningWindow((forme[1], forme[0]), cv2.CV_32F)
        else:
            _HANNING26[forme] = np.outer(np.hanning(forme[0]), np.hanning(forme[1])).astype(np.float32)
    return _HANNING26[forme]


def correlation26(avant, apres):
    """Shift (dx, dy) that takes `avant` onto `apres`, and the response of the correlation peak (0..1)."""
    fenetre = _hanning26(avant.shape)
    if cv2 is not None:
        (dx, dy), reponse = cv2.phaseCorrelate(avant, apres, fenetre)
        return float(dx), float(dy), float(reponse)
    f = np.fft.rfft2((avant-avant.mean())*fenetre)
    g = np.fft.rfft2((apres-apres.mean())*fenetre)
    croix = g*f.conj()
    surface = np.fft.irfft2(croix/np.maximum(np.abs(croix), 1e-8), s=avant.shape)
    y, x = np.unravel_index(int(surface.argmax()), surface.shape)
    total = float(np.abs(surface).sum()) or 1.
    ys, xs = [(y+d) % surface.shape[0] for d in (-2, -1, 0, 1, 2)], [(x+d) % surface.shape[1] for d in (-2, -1, 0, 1, 2)]
    reponse = float(np.abs(surface[np.ix_(ys, xs)]).sum())/total
    dy = y-surface.shape[0] if y > surface.shape[0]//2 else y
    dx = x-surface.shape[1] if x > surface.shape[1]//2 else x
    return float(dx), float(dy), reponse


def camera26(avant, apres, boite, reduction, limite=DECALAGE26):
    """Camera translation between two grey analysis frames, in analysis pixels, or None.

    The correlation is windowed on the inner field only (the HUD band is left out), and the shift is kept only
    when the peak is sharp, the shift is physically possible and the registered frames agree."""
    x0, y0, x1, y1 = boite
    mx, my = max(1, round((x1-x0)*HUD26/COLS26)), max(1, round((y1-y0)*HUD26/ROWS26))
    a, b = avant[y0+my:y1-my, x0+mx:x1-mx], apres[y0+my:y1-my, x0+mx:x1-mx]
    if a.shape[0] < 16 or a.shape[1] < 16:
        return None
    change = cv2.absdiff(a, b) if cv2 is not None else np.abs(a.astype(np.int16)-b)
    if (cv2.countNonZero(cv2.compare(change, SEUIL26, cv2.CMP_GE)) if cv2 is not None
            else int((change >= SEUIL26).sum())) < .005*a.size:
        return None
    pas = 2 if min(a.shape) >= 64 else 1
    dx, dy, reponse = correlation26(np.ascontiguousarray(a[::pas, ::pas], dtype=np.float32),
                                    np.ascontiguousarray(b[::pas, ::pas], dtype=np.float32))
    dx, dy = dx*pas, dy*pas
    if reponse < REPONSE26 or math.hypot(dx, dy) < .5 or math.hypot(dx, dy)*reduction > limite:
        return None
    ix, iy = int(round(dx)), int(round(dy))
    h, l = a.shape
    if abs(ix) >= l or abs(iy) >= h:
        return None
    avant_r = a[max(0, -iy):h-max(0, iy), max(0, -ix):l-max(0, ix)]         # the previous frame, registered
    apres_r = b[max(0, iy):h-max(0, -iy), max(0, ix):l-max(0, -ix)]         # the frame now
    avant_ici = a[max(0, iy):h-max(0, -iy), max(0, ix):l-max(0, -ix)]       # the previous frame, same place
    if avant_r.size < RECOUVREMENT26*a.size:
        return None

    def loin(x, y):
        return (cv2.absdiff(x, y) if cv2 is not None else np.abs(x.astype(np.int16)-y)) >= SEUIL26

    # objects that drift together over a still background are not a camera: what does not move must be rare
    fond = int(np.bincount(b[::2, ::2].ravel(), minlength=256).argmax())
    bas, haut = max(0, fond-SEUIL26), min(255, fond+SEUIL26)
    plein = (apres_r <= bas) | (apres_r >= haut)
    matiere = plein | (avant_r <= bas) | (avant_r >= haut)
    n_matiere = int(np.count_nonzero(matiere))
    if n_matiere < .005*matiere.size:
        return None
    desaccord = loin(apres_r, avant_r)
    accord = 1.-np.count_nonzero(desaccord & matiere)/n_matiere
    brut_m = (b <= bas) | (b >= haut) | (a <= bas) | (a >= haut)
    brut = 1.-np.count_nonzero(change[brut_m] >= SEUIL26)/max(1, int(np.count_nonzero(brut_m)))
    if accord < ACCORD26 or accord <= brut:
        return None
    # a camera moves everything: something that stayed where it was, and so no longer matches once the
    # frames are registered, is a still object, and what moved around it was not the camera
    reste = desaccord & plein & ~loin(apres_r, avant_ici)
    if np.count_nonzero(reste) >= max(4, .04*n_matiere):
        return None
    return dx, dy


# ---- blobs ----

@dataclass
class Blob26:
    x: float                   # centre, analysis pixels
    y: float
    l: float                   # box
    h: float
    aire: float
    rgb: tuple
    plein: float               # share of the box the blob fills
    mobile: bool = False       # the compensated difference touches it


def _etiqueter26(masque):
    """Connected components of a boolean mask -> (labels, [x, y, w, h, area] rows, centroids), label 0 first."""
    if cv2 is not None:
        if masque.dtype != np.uint8:
            masque = masque.astype(np.uint8)
        n, etiquettes, stats, centres = cv2.connectedComponentsWithStats(masque, 8, cv2.CV_32S)
        return etiquettes, stats[:n], centres[:n]
    h, l = masque.shape
    etiquettes = np.zeros((h, l), np.int32)
    stats, centres = [(0, 0, l, h, 0)], [(0., 0.)]
    restants = set(zip(*(int_ for int_ in map(lambda v: v.tolist(), np.nonzero(masque)))))
    while restants:
        pile, groupe = [restants.pop()], []
        while pile:
            r, c = pile.pop()
            groupe.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    voisin = (r+dr, c+dc)
                    if voisin in restants:
                        restants.remove(voisin)
                        pile.append(voisin)
        rs, cs = np.array([g[0] for g in groupe]), np.array([g[1] for g in groupe])
        etiquettes[rs, cs] = len(stats)
        stats.append((int(cs.min()), int(rs.min()), int(cs.max()-cs.min()+1), int(rs.max()-rs.min()+1), len(groupe)))
        centres.append((float(cs.mean()), float(rs.mean())))
    return etiquettes, np.array(stats, np.int32), np.array(centres, np.float64)


def _ouvrir26(masque):
    if cv2 is not None:
        return cv2.morphologyEx(masque.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    masque = masque.astype(bool)
    h, l = masque.shape
    borde = np.zeros((h+2, l+2), bool)
    borde[1:-1, 1:-1] = masque
    erode = np.ones((h, l), bool)
    for dr in range(3):
        for dc in range(3):
            erode &= borde[dr:dr+h, dc:dc+l]
    borde[1:-1, 1:-1] = erode
    dilate = np.zeros((h, l), bool)
    for dr in range(3):
        for dc in range(3):
            dilate |= borde[dr:dr+h, dc:dc+l]
    return dilate.astype(np.uint8)


def codes26(rgb):
    """Each pixel's colour as one 12-bit code (4 bits per channel)."""
    a = rgb >> 4
    return (a[..., 0].astype(np.uint16) << 8) | (a[..., 1].astype(np.uint16) << 4) | a[..., 2]


class Fond26:
    """The colours that cover the game area. They are read twice a second; every frame is then cut against
    them with a tolerance, so compression ripples and a level sitting on a bin edge stay background."""

    TOLERANCE26 = 14

    def __init__(self):
        self.couleurs, self.images = (), 0
        self.parts = {}                          # blobs of the last frame, already cut into their parts
        self.bruit = False                       # the last frame held more specks than objects

    def lire(self, zone):
        petit = zone[::2, ::2].reshape(-1, 3)
        code = codes26(petit)
        compte = np.bincount(code, minlength=4096)
        total = max(1, int(compte.sum()))
        frequents = [int(c) for c in np.flatnonzero(compte >= .02*total)]
        if not frequents:
            self.couleurs = ()
            return
        sommes = [np.bincount(code, weights=petit[:, k], minlength=4096) for k in range(3)]
        moyennes = {c: tuple(float(sommes[k][c]/compte[c]) for k in range(3)) for c in frequents}
        groupes = []                                    # [share, [codes]]
        for c in sorted(frequents, key=lambda c: -compte[c]):
            for g in groupes:
                if max(abs(a-b) for a, b in zip(moyennes[c], moyennes[g[1][0]])) <= 20:
                    g[0] += compte[c]/total
                    g[1].append(c)
                    break
            else:
                groupes.append([compte[c]/total, [c]])
        self.couleurs = tuple(moyennes[c] for part, membres in groupes if part >= FOND26 for c in membres)

    def encre(self, zone, image=None):
        """uint8 mask (0 or 255) of what is not background; None when the area has no background colour.

        The background colours are those that cover the whole frame (`image`), not the game area alone: on
        a title card cut tight around two buttons, the buttons are not the background."""
        self.images += 1
        if self.images % 10 == 1:
            self.lire(zone if image is None else image)
        if not self.couleurs:
            return None
        fond = None
        for c in self.couleurs:
            bas = tuple(max(0., v-self.TOLERANCE26) for v in c)
            haut = tuple(min(255., v+self.TOLERANCE26) for v in c)
            if cv2 is not None:
                m = cv2.inRange(zone, np.array(bas), np.array(haut))
                fond = m if fond is None else cv2.bitwise_or(fond, m)
            else:
                m = ((zone >= np.array(bas)) & (zone <= np.array(haut))).all(axis=-1)
                fond = m if fond is None else fond | m
        return cv2.bitwise_not(fond) if cv2 is not None else (~fond).astype(np.uint8)*255


def segmenter26(rgb, boite, reduction, fond, mouvement=None):
    """Blobs of the game area: connected pixels that are not background, largest first, 24 at most.

    Returns (blobs, share of the area that is not background). A frame without a background colour (a photo,
    a gradient) gives no colour blob: the caller then falls back on what moved."""
    x0, y0, x1, y1 = boite
    zone = rgb[y0:y1, x0:x1]
    masque = fond.encre(zone, rgb)
    if masque is None:
        return [], 1.
    surface = zone.shape[0]*zone.shape[1]
    encre = float(np.count_nonzero(masque))/surface
    if encre > .6:
        return [], encre
    if fond.bruit:                                          # the last frame was full of specks: open first
        masque = _ouvrir26(masque)
    etiquettes, stats, centres = _etiqueter26(masque)
    if len(stats)-1 > BRUIT26 and not fond.bruit:
        etiquettes, stats, centres = _etiqueter26(_ouvrir26(masque))
        fond.bruit = True
    elif fond.bruit and len(stats)-1 <= BRUIT26//4:
        fond.bruit = False                                  # calm again: small objects are kept whole
    mini = max(2, math.ceil(AIRE_MIN26/reduction**2))
    aires = stats[1:, 4]
    garder = np.flatnonzero((aires >= mini) & (aires <= AIRE_MAX26*surface))+1
    garder = garder[np.argsort(-stats[garder, 4], kind="stable")][:TOP26]
    blobs, connus, vus = [], fond.parts, {}
    for i in garder:
        bx, by, bl, bh, aire = (int(v) for v in stats[i])
        mobile = bool(mouvement is not None and mouvement[y0+by:y0+by+bh, x0+bx:x0+bx+bl].any())
        cle = (bx, by, bl, bh, aire)
        parts = None if mobile else connus.get(cle)         # a blob that did not change is not cut again
        if parts is None:
            entier = (float(centres[i][0])-bx, float(centres[i][1])-by, float(bl), float(bh), float(aire))
            if fond.bruit:                                  # a storm of specks: no time to cut blobs apart
                c = zone[min(by+bh-1, int(centres[i][1])), min(bx+bl-1, int(centres[i][0]))]
                parts = [(*entier, (float(c[0]), float(c[1]), float(c[2])))]
            else:
                parts = _parts26(zone[by:by+bh, bx:bx+bl], etiquettes[by:by+bh, bx:bx+bl], i, entier, mini)
        vus[cle] = parts
        for (cx, cy, l, h, a, couleur) in parts:
            blobs.append(Blob26(x0+bx+cx, y0+by+cy, l, h, a, couleur, a/(l*h), mobile))
    fond.parts = vus
    blobs.sort(key=lambda b: -b.aire)
    return blobs[:TOP26], encre


def _parts26(pixels, etiquettes, numero, entier, mini):
    """One blob as its parts: two objects of different colours that touch are two objects.

    A few dozen samples of the blob tell its main colour. When nearly all of it has that colour, or when the
    rest lies inside the box of the main colour (an eye, a rim, a label on a button), the blob stays whole.
    When two colours sit side by side, each becomes a blob. Yields (centre x, centre y, width, height, area,
    colour) in the blob's own box."""
    aire = entier[4]
    h, l = etiquettes.shape
    # five probes first: a blob that is one colour at its centre and at its four quarters is one object
    probes = [(int(entier[1]), int(entier[0]))]+[(h*a//4, l*b//4) for a in (1, 3) for b in (1, 3)]
    vues = [pixels[y, x] for y, x in probes if etiquettes[y, x] == numero]
    if len(vues) >= 3:
        r, g, b = zip(*((int(v[0]), int(v[1]), int(v[2])) for v in vues))
        if max(max(r)-min(r), max(g)-min(g), max(b)-min(b)) <= 24:
            return [(*entier, (sum(r)/len(r), sum(g)/len(g), sum(b)/len(b)))]
    pas = max(1, int(math.sqrt(aire))//8)
    ys, xs = np.nonzero(etiquettes[::pas, ::pas] == numero)
    if not len(xs):
        ys, xs = np.nonzero(etiquettes == numero)
        pas = 1
    couleurs = pixels[::pas, ::pas][ys, xs].astype(np.int16)
    moyenne = couleurs.mean(axis=0)
    tout = [(*entier, (float(moyenne[0]), float(moyenne[1]), float(moyenne[2])))]
    if aire < 4*mini or len(xs) < 8:
        return tout
    codes = ((couleurs[:, 0] >> 5) << 6) | ((couleurs[:, 1] >> 5) << 3) | (couleurs[:, 2] >> 5)
    reference = couleurs[codes == np.bincount(codes).argmax()].mean(axis=0)
    proche = np.abs(couleurs-reference).max(axis=1) <= 48
    n = int(proche.sum())
    if n >= .85*len(xs) or len(xs)-n < 3:
        return [(*entier, (float(reference[0]), float(reference[1]), float(reference[2])))] if n >= .85*len(xs) else tout

    def boite(masque):
        return xs[masque].min(), ys[masque].min(), xs[masque].max(), ys[masque].max()

    a, b = boite(proche), boite(~proche)
    dans = lambda p, q: p[0] >= q[0] and p[1] >= q[1] and p[2] <= q[2] and p[3] <= q[3]
    if dans(a, b) or dans(b, a):
        return tout                                         # one inside the other: one object
    ys, xs = np.nonzero(etiquettes == numero)               # side by side: cut at full resolution
    couleurs = pixels[ys, xs].astype(np.int16)
    proche = np.abs(couleurs-reference).max(axis=1) <= 48
    parts = []
    for masque in (proche, ~proche):
        if masque.sum() < mini:
            return tout
        mx, my, c = xs[masque], ys[masque], couleurs[masque].mean(axis=0)
        parts.append((float(mx.mean()), float(my.mean()), float(mx.max()-mx.min()+1), float(my.max()-my.min()+1),
                      float(len(mx)), (float(c[0]), float(c[1]), float(c[2]))))
    return parts


def mobiles26(mouvement, rgb, boite, reduction):
    """Fallback blobs for a frame whose colours cannot be segmented: what the compensated difference shows."""
    x0, y0, x1, y1 = boite
    etiquettes, stats, centres = _etiqueter26(mouvement[y0:y1, x0:x1])
    surface = (y1-y0)*(x1-x0)
    mini = max(2, math.ceil(AIRE_MIN26/reduction**2))
    ordre = [i for i in np.argsort(-stats[:, 4], kind="stable") if i and mini <= stats[i, 4] <= AIRE_MAX26*surface]
    blobs = []
    for i in ordre[:TOP26]:
        bx, by, bl, bh, aire = (int(v) for v in stats[i])
        dedans = etiquettes[by:by+bh, bx:bx+bl] == i
        couleur = rgb[y0+by:y0+by+bh, x0+bx:x0+bx+bl][dedans].mean(axis=0)
        blobs.append(Blob26(x0+float(centres[i][0]), y0+float(centres[i][1]), float(bl), float(bh), float(aire),
                            tuple(float(v) for v in couleur), aire/float(bl*bh), True))
    return blobs


# ---- identity ----

@dataclass
class Piste26:
    id: int
    x: float
    y: float
    l: float
    h: float
    aire: float
    rgb: tuple
    plein: float
    ne: float                                  # game time of the first detection
    vx: float = 0.                             # analysis pixels per second
    vy: float = 0.
    age: int = 1                               # frames with a detection
    perdu: int = 0                             # frames since the last detection
    immobile: int = 0                          # frames in a row without a move
    trajet: float = 0.                         # pixels travelled since birth
    x0: float = 0.                             # where it was first seen
    y0: float = 0.
    champ: list = field(default_factory=lambda: [1e9, 1e9, -1e9, -1e9])   # box of everywhere it has been
    mx: float = 0.                             # the last measured centre, unfiltered
    my: float = 0.
    espece: int = -1
    texte: bool = False                        # a line of glyphs, not an object
    decor: bool = False                        # a bar, a floor, a wall: it spans most of the game area
    p: list = field(default_factory=lambda: [25., 0., 400.])   # position / cross / velocity variances
    passe: int = 5                             # association pass that matched the last detection

    @property
    def vitesse(self):
        return math.hypot(self.vx, self.vy)

    @property
    def stable(self):
        return self.age >= AGE_STABLE26 and self.perdu <= 2

    @property
    def ecart(self):
        """Distance from where the track was first seen."""
        return math.hypot(self.x-self.x0, self.y-self.y0)

    @property
    def course(self):
        """Extent of the ground the track has covered: a shape that only jitters in place covers none."""
        return max(self.champ[2]-self.champ[0], self.champ[3]-self.champ[1], 0.)

    def boite(self):
        return self.x-self.l/2, self.y-self.h/2, self.x+self.l/2, self.y+self.h/2

    def prevoir(self, dt):
        return self.x+self.vx*dt, self.y+self.vy*dt


class Suivi26:
    """Persistent identities: five association passes, one constant-velocity Kalman filter per track.

    Pass 1 same colour, shape and place; pass 2 same object moved further; pass 3 same place, new colour (a
    flash, a blink); pass 4 same place, new size (overlapping boxes); pass 5 a new identity. A track without a
    detection coasts on its filter for 6 frames before it is dropped."""

    # process (px/s^2)^2 and measurement (px^2) noise: what a key does to a player is an abrupt change of
    # velocity, so the filter must follow a measure within a frame and only smooths the velocity
    Q26, R26 = 4e5, .25

    def __init__(self):
        self.pistes, self.suivant = [], 1

    def purger(self, *, vitesses=False):
        if vitesses:
            for p in self.pistes:
                p.vx = p.vy = 0.
                p.p = [25., 0., 400.]
        else:
            self.pistes = []

    def _identite(self):
        pris = {p.id for p in self.pistes}
        for _ in range(99):
            ident, self.suivant = self.suivant, self.suivant % 99+1
            if ident not in pris:
                return ident
        return max(pris)+1

    def _corriger(self, p, b, dt):
        pxx, pxv, pvv = p.p
        q = self.Q26
        pxx, pxv, pvv = pxx+2*dt*pxv+dt*dt*pvv+q*dt**4/4, pxv+dt*pvv+q*dt**3/2, pvv+q*dt*dt
        kx, kv = pxx/(pxx+self.R26), pxv/(pxx+self.R26)
        for axe, vit, mesure in (("x", "vx", b.x), ("y", "vy", b.y)):
            prevu = getattr(p, axe)+getattr(p, vit)*dt
            ecart = mesure-prevu
            setattr(p, axe, prevu+kx*ecart)
            setattr(p, vit, getattr(p, vit)+kv*ecart)
        p.p = [(1-kx)*pxx, (1-kx)*pxv, pvv-kv*pxv]

    def suivre(self, blobs, t, dt, decalage=(0., 0.)):
        """Associate the blobs of one frame; `decalage` is the camera shift since the previous frame."""
        dt = max(DT_MIN26, min(DT_MAX26, dt))
        pistes = self.pistes
        if decalage[0] or decalage[1]:
            for p in pistes:
                p.x, p.y = p.x+decalage[0], p.y+decalage[1]
                p.mx, p.my = p.mx+decalage[0], p.my+decalage[1]
        libres_p, libres_b = set(range(len(pistes))), set(range(len(blobs)))
        if pistes and blobs:
            large = max(1., dt/SIM_DT26)**.5                # a longer step: a wider search
            P = np.array([(p.x+p.vx*dt, p.y+p.vy*dt, p.l, p.h, p.aire, p.rgb[0], p.rgb[1], p.rgb[2], p.vitesse)
                          for p in pistes])
            B = np.array([(b.x, b.y, b.l, b.h, b.aire, b.rgb[0], b.rgb[1], b.rgb[2]) for b in blobs])
            dx, dy = P[:, None, 0]-B[None, :, 0], P[:, None, 1]-B[None, :, 1]
            D = np.hypot(dx, dy)
            C = np.abs(P[:, None, 5:8]-B[None, :, 5:8]).max(axis=2)
            A = B[None, :, 4]/np.maximum(P[:, None, 4], 1.)
            T = np.maximum(P[:, 2], P[:, 3])[:, None]
            pres = D <= np.maximum(3., .6*T)*large
            forme = (A >= .6) & (A <= 1.65)
            meme = C <= COULEUR26
            ix = np.minimum(P[:, None, 0]+P[:, None, 2]/2, B[None, :, 0]+B[None, :, 2]/2)-np.maximum(
                P[:, None, 0]-P[:, None, 2]/2, B[None, :, 0]-B[None, :, 2]/2)
            iy = np.minimum(P[:, None, 1]+P[:, None, 3]/2, B[None, :, 1]+B[None, :, 3]/2)-np.maximum(
                P[:, None, 1]-P[:, None, 3]/2, B[None, :, 1]-B[None, :, 3]/2)
            commun = np.clip(ix, 0, None)*np.clip(iy, 0, None)
            iou = commun/np.maximum(P[:, None, 2]*P[:, None, 3]+B[None, :, 2]*B[None, :, 3]-commun, 1e-6)
            passes = ((pres & forme & meme, D),
                      ((D <= (np.maximum(8., 2.5*T)+P[:, 8:9]*dt)*large) & (A >= .5) & (A <= 2.) & meme, D),
                      (pres & forme, D),
                      (iou >= .3, 1.-iou))
            for numero, (admis, cout) in enumerate(passes, 1):
                if not libres_p or not libres_b:
                    break
                paires = np.argwhere(admis)
                if not len(paires):
                    continue
                for k in np.argsort(cout[paires[:, 0], paires[:, 1]], kind="stable"):
                    i, j = int(paires[k, 0]), int(paires[k, 1])
                    if i in libres_p and j in libres_b:
                        libres_p.discard(i)
                        libres_b.discard(j)
                        self._associer(pistes[i], blobs[j], dt, numero)
        for i in libres_p:                                  # coasting
            p = pistes[i]
            p.perdu += 1
            p.x, p.y = p.prevoir(dt)
            p.p[0] += 2*dt*p.p[1]+dt*dt*p.p[2]
        # coasting is for what was seen twice (a player that blinks comes back): a speck seen once is dropped
        self.pistes = [p for p in pistes if p.perdu <= (PERDU26 if p.age >= 2 else 0)]
        for j in sorted(libres_b):                          # pass 5
            b = blobs[j]
            self.pistes.append(Piste26(self._identite(), b.x, b.y, b.l, b.h, b.aire, b.rgb, b.plein, t,
                                       x0=b.x, y0=b.y, mx=b.x, my=b.y))
        return self.pistes

    def _associer(self, p, b, dt, numero):
        ax, ay = p.x, p.y
        self._corriger(p, b, dt)
        pas = math.hypot(b.x-ax, b.y-ay)
        p.trajet += pas
        p.immobile = p.immobile+1 if pas < .35 else 0
        if p.immobile >= 2:
            p.vx = p.vy = 0.
        lisse = .5 if numero in (1, 2) else 1.
        p.l, p.h = p.l+(b.l-p.l)*lisse, p.h+(b.h-p.h)*lisse
        p.aire, p.plein = p.aire+(b.aire-p.aire)*lisse, p.plein+(b.plein-p.plein)*lisse
        if numero != 3:
            p.rgb = tuple(a+(c-a)*.5 for a, c in zip(p.rgb, b.rgb))
        p.age, p.perdu, p.passe = p.age+1, 0, numero
        p.mx, p.my = b.x, b.y
        c = p.champ
        c[0], c[1], c[2], c[3] = min(c[0], p.x), min(c[1], p.y), max(c[2], p.x), max(c[3], p.y)


# ---- species and what they do to the player ----

def descripteur26(p):
    """Twelve numbers that describe what a track looks like and how it moves."""
    r, g, b = (v/255. for v in p.rgb)
    haut, bas = max(r, g, b), min(r, g, b)
    cap = math.atan2(p.vy, p.vx) if p.vitesse > 1. else 0.
    return (r, g, b, haut-bas, haut, math.log1p(p.aire)/8., math.log(max(p.l, 1.)/max(p.h, 1.))/2., p.plein,
            math.log1p(p.vitesse)/7., min(1., p.trajet/max(1., p.age)/4.), math.cos(cap)*min(1., p.vitesse/40.),
            math.sin(cap)*min(1., p.vitesse/40.))


class Especes26:
    """Tracks that look alike form a species. A species is dangerous only on evidence, and a species that pays
    is never dangerous."""

    POIDS26 = (2., 2., 2., 1., 1., .4, .6, .4, 0., 0., 0., 0.)   # appearance decides the species, motion describes it
    SEUIL26 = .22

    def __init__(self):
        self.centres, self.effectifs = [], []
        self.morts, self.contacts, self.gains = {}, {}, {}

    def classer(self, p):
        d = descripteur26(p)
        if p.espece >= 0:
            centre = self.centres[p.espece]
            self.centres[p.espece] = tuple(c+(v-c)*.05 for c, v in zip(centre, d))
            return p.espece
        meilleur, ecart = -1, self.SEUIL26
        for i, centre in enumerate(self.centres):
            e = math.sqrt(sum(w*(a-b)**2 for w, a, b in zip(self.POIDS26, centre, d)))
            if e < ecart:
                meilleur, ecart = i, e
        if meilleur < 0:
            self.centres.append(d)
            self.effectifs.append(0)
            meilleur = len(self.centres)-1
        self.effectifs[meilleur] += 1
        p.espece = meilleur
        return meilleur

    def mort(self, espece, *, contact):
        """A life was lost while this species touched or closed on the player."""
        self.morts[espece] = self.morts.get(espece, 0)+1
        if contact:
            self.contacts[espece] = self.contacts.get(espece, 0)+1

    def gain(self, espece):
        """The score rose on a contact with this species: it is not a danger, whatever was thought before."""
        self.gains[espece] = self.gains.get(espece, 0)+1
        self.morts.pop(espece, None)
        self.contacts.pop(espece, None)

    def danger(self, espece):
        if espece < 0 or self.gains.get(espece):
            return False
        return self.morts.get(espece, 0) >= 2 or self.contacts.get(espece, 0) >= 1

    def bonus(self, espece):
        return bool(self.gains.get(espece))


class Gravite26:
    """Gravity is asserted only after three falls whose downward accelerations agree within 20 %."""

    def __init__(self):
        self.chutes, self.courante, self.vy = [], [], None

    def voir(self, vy, dt, *, appuye_vertical=False):
        if self.vy is not None and not appuye_vertical and dt > 0:
            ay = (vy-self.vy)/dt
            if ay > 20. and vy > 0:
                self.courante.append(ay)
            else:
                self._clore()
        else:
            self._clore()
        self.vy = vy

    def _clore(self):
        if len(self.courante) >= 4:
            self.chutes = (self.chutes+[float(np.median(self.courante))])[-8:]
        self.courante = []

    @property
    def g(self):
        if len(self.chutes) < 3:
            return None
        moyenne = float(np.mean(self.chutes))
        if moyenne <= 0 or float(np.std(self.chutes))/moyenne >= .2:
            return None
        return moyenne


# ---- one frame ----

@dataclass
class Scene26:
    t: float = 0.
    connue: bool = False               # there was a previous frame to compare with
    playfield_cells: int = 0
    hud_cells: int = 0
    camera: tuple | None = None        # analysis pixels per frame
    rupture: bool = False              # more than a quarter of the cells changed: another screen
    encre: float = 0.
    blobs: int = 0
    cpu_ms: float = 0.


class Vision26:
    """Everything the hot lane knows about the game, updated once per frame."""

    def __init__(self, largeur, hauteur):
        self.mapper = CoordMapper26(largeur, hauteur, reduction26(largeur, hauteur))
        self.roi = Roi26(self.mapper)
        self.suivi, self.especes, self.gravite, self.fond = Suivi26(), Especes26(), Gravite26(), Fond26()
        self.gris = self.rgb = None
        self.t = None
        self.scene = Scene26()
        self.hud = np.zeros((ROWS26, COLS26), np.uint8)       # cells where something changed without moving
        self.cellules = np.zeros((ROWS26, COLS26), bool)
        self.avatar = None                                    # track identity of the player, set by the controller
        self.roi_t = -10.
        self.calme = 0                                        # frames in a row without playfield change
        self.change_t = 0.                                    # game time of the last playfield change
        self.touches_tenues = False                           # a direction key is held (set by the agent)
        self._chute = None                                    # (track, measured y) of the player last frame
        self.contacts = deque(maxlen=160)                     # (time, track, species, edge contact while closing)
        self.fins = {}                                        # track -> time it was last seen

    # -- helpers
    @property
    def calme_s(self):
        """Seconds of game time since the playfield last changed."""
        return (self.t or 0.)-self.change_t

    def piste(self, ident):
        return next((p for p in self.suivi.pistes if p.id == ident), None)

    def purger(self, *, vitesses=False):
        """A reload or a new space: positions (or only velocities) are not carried over."""
        self.suivi.purger(vitesses=vitesses)
        if not vitesses:
            self.avatar = None
            self.hud[:] = 0

    def _cellules(self, masque, boite):
        x0, y0, x1, y1 = boite
        zone = masque[y0:y1, x0:x1]
        if cv2 is not None:
            part = cv2.resize(zone.astype(np.float32), (COLS26, ROWS26), interpolation=cv2.INTER_AREA)
        else:
            h, l = zone.shape
            ys, xs = np.linspace(0, h, ROWS26+1).astype(int), np.linspace(0, l, COLS26+1).astype(int)
            part = np.array([[zone[ys[r]:max(ys[r]+1, ys[r+1]), xs[c]:max(xs[c]+1, xs[c+1])].mean()
                              for c in range(COLS26)] for r in range(ROWS26)], np.float32)
        return part >= CELLULE26

    def cellule(self, x, y):
        """Grid cell (row, column) of an analysis position."""
        x0, y0, x1, y1 = self.mapper.roi_analyse()
        return (max(0, min(ROWS26-1, int((y-y0)*ROWS26/max(1, y1-y0)))),
                max(0, min(COLS26-1, int((x-x0)*COLS26/max(1, x1-x0)))))

    # -- the hot lane
    def voir(self, image, t, *, transition=False):
        """One frame: an encoded image or an analysis-size RGB array."""
        from time import perf_counter
        debut = perf_counter()
        rgb = decoder26(image, self.mapper.reduction) if isinstance(image, (bytes, bytearray, memoryview)) else image
        gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if cv2 is not None else (
            rgb.astype(np.uint16) @ np.array([77, 150, 29], np.uint16) >> 8).astype(np.uint8)
        dt = SIM_DT26 if self.t is None else t-self.t
        if self.gris is None or self.gris.shape != gris.shape:
            self.roi.evaluer(rgb)
            self.roi_t = t
            self.gris, self.rgb, self.t = gris, rgb, t
            blobs, encre = segmenter26(rgb, self.mapper.roi_analyse(), self.mapper.reduction, self.fond)
            self.suivi.suivre(blobs, t, SIM_DT26)
            self.scene = Scene26(t, encre=encre, blobs=len(blobs), cpu_ms=(perf_counter()-debut)*1000)
            return self.scene
        if dt <= 0:
            return self.scene
        if dt > DT_PURGE26:
            self.suivi.purger(vitesses=True)
        boite = self.mapper.roi_analyse()
        camera = camera26(self.gris, gris, boite, self.mapper.reduction,
                          DECALAGE26*max(1., dt/SIM_DT26))
        if camera is None:
            ecart = cv2.absdiff(gris, self.gris) if cv2 is not None else np.abs(
                gris.astype(np.int16)-self.gris).astype(np.uint8)
            mouvement = ecart >= SEUIL26
        else:
            ix, iy = int(round(camera[0])), int(round(camera[1]))
            h, l = gris.shape
            mouvement = np.zeros((h, l), bool)
            a = self.gris[max(0, -iy):h-max(0, iy), max(0, -ix):l-max(0, ix)].astype(np.int16)
            b = gris[max(0, iy):h-max(0, -iy), max(0, ix):l-max(0, -ix)]
            mouvement[max(0, iy):h-max(0, -iy), max(0, ix):l-max(0, -ix)] = np.abs(b-a) >= SEUIL26
        cellules = self._cellules(mouvement, boite)
        part = float(cellules.mean())
        rupture = part > RUPTURE26 and camera is None
        if rupture or transition or t-self.roi_t >= 2.:
            self.roi_t = t
            if self.roi.evaluer(rgb):
                boite = self.mapper.roi_analyse()
                cellules = self._cellules(mouvement, boite)
        if rupture and self.fond.images % 10 > 5:           # a new screen: its colours are read again soon
            self.fond.images = 0
        blobs, encre = segmenter26(rgb, boite, self.mapper.reduction, self.fond, mouvement)
        if not blobs and encre > .6 and mouvement.any():
            blobs = mobiles26(_ouvrir26(mouvement), rgb, boite, self.mapper.reduction)
        if rupture:                                         # a flash or a new screen: tracks that are gone will
            self.hud[:] = 0                                 # coast out by themselves, the others keep their names
        avant = {p.id for p in self.suivi.pistes}
        self.suivi.suivre(blobs, t, dt, camera or (0., 0.))
        self._classer(boite)
        self.t = t
        self._noter_contacts(t, avant)
        # a cell that changed with no moving track on it is a counter, a bar, a text: the HUD
        occupe = np.zeros((ROWS26, COLS26), bool)
        for p in self.suivi.pistes:
            if p.perdu == 0 and (p.immobile < 2 or p.passe == 5) and not p.texte:
                r, c = self.cellule(p.x, p.y)
                dr = int(p.h*ROWS26/max(1, boite[3]-boite[1])/2)+1
                dc = int(p.l*COLS26/max(1, boite[2]-boite[0])/2)+1
                occupe[max(0, r-dr):r+dr+1, max(0, c-dc):c+dc+1] = True
        bord = np.zeros((ROWS26, COLS26), bool)
        bord[:HUD26], bord[-HUD26:], bord[:, :HUD26], bord[:, -HUD26:] = True, True, True, True
        fixe = cellules & ~occupe & bord
        self.hud[fixe] = np.minimum(self.hud[fixe], 250)+2
        self.hud[~fixe & (self.hud > 0)] -= 1 if not rupture else 0
        hud = fixe if camera is None else np.zeros_like(fixe)
        self.cellules = cellules
        n_hud = int(hud.sum())
        n_jeu = int(cellules.sum())-n_hud
        self.calme = self.calme+1 if n_jeu == 0 else 0
        if n_jeu:
            self.change_t = t
        avatar = self.piste(self.avatar) if self.avatar is not None else None
        if avatar is not None and avatar.perdu == 0:        # measured centres: a filter invents accelerations
            if self._chute is not None and self._chute[0] == avatar.id:
                self.gravite.voir((avatar.my-self._chute[1])/dt, dt, appuye_vertical=self.touches_tenues)
            self._chute = (avatar.id, avatar.my)
        else:
            self._chute = None
        self.gris, self.rgb, self.t = gris, rgb, t
        self.scene = Scene26(t, True, n_jeu, n_hud, camera, rupture, encre, len(blobs),
                             (perf_counter()-debut)*1000)
        return self.scene

    def _classer(self, boite):
        haut_texte = max(3., .05*(boite[3]-boite[1]))
        for p in self.suivi.pistes:
            if p.age == AGE_STABLE26 or (p.age > AGE_STABLE26 and p.age % 20 == 0):
                p.texte = (p.h <= haut_texte and p.l >= 2.5*p.h and p.ecart < 2.) or (
                    p.h <= haut_texte and p.ecart < 1. and self._bande(p, boite) and p.aire <= 1.2*haut_texte**2)
                # a bar, a floor, a wall: it does not move and spans the frame from side to side
                p.decor = p.ecart < 2. and (p.l >= .85*self.mapper.largeur/self.mapper.reduction
                                            or p.h >= .85*self.mapper.hauteur/self.mapper.reduction)
                if not p.texte and not p.decor:
                    self.especes.classer(p)

    def _bande(self, p, boite):
        r, c = self.cellule(p.x, p.y)
        return r < HUD26 or r >= ROWS26-HUD26

    # -- what the player touches
    def distance_bords(self, a, b):
        """Edge-to-edge distance of two tracks, in native pixels."""
        dx = max(0., abs(a.x-b.x)-(a.l+b.l)/2)
        dy = max(0., abs(a.y-b.y)-(a.h+b.h)/2)
        return math.hypot(dx, dy)*self.mapper.reduction

    def voisins(self, rayon=CONTACT26):
        """Tracks in contact with the player, with their closing speed (analysis pixels per second)."""
        avatar = self.piste(self.avatar) if self.avatar is not None else None
        if avatar is None:
            return []
        proches = []
        for p in self.suivi.pistes:
            if p.id == avatar.id or p.texte or p.decor or p.espece < 0 or p.perdu > 2:
                continue
            d = self.distance_bords(avatar, p)
            if d <= rayon:
                ux, uy = avatar.x-p.x, avatar.y-p.y
                n = math.hypot(ux, uy) or 1.
                approche = ((p.vx-avatar.vx)*ux+(p.vy-avatar.vy)*uy)/n
                proches.append((p, d, approche))
        return proches

    def _noter_contacts(self, t, avant):
        """Remember what the player touches, and when each track was last seen.

        A counter read off the HUD changes a second or two after the contact that caused it: by then the
        player may have respawned and the thing may be gone. What is touched and then vanishes was picked
        up; what is touched and goes on its way is an obstacle."""
        vivants = {p.id for p in self.suivi.pistes}
        for ident in avant-vivants:
            self.fins[ident] = t
        if len(self.fins) > 256:
            for ident in sorted(self.fins, key=self.fins.get)[:128]:
                del self.fins[ident]
        for p, d, approche in self.voisins(2*CONTACT26):
            self.contacts.append((t, p.id, p.espece, d < CONTACT26 and approche > 0))

    def _touches(self, depuis):
        """{species: (touched edge to edge while closing, the thing outlived the contact)} since `depuis`."""
        bilan = {}
        for t, ident, espece, contact in self.contacts:
            if t < depuis:
                continue
            survit = self.piste(ident) is not None or self.fins.get(ident, t)-t >= .3
            ancien = bilan.get(espece, (False, False))
            bilan[espece] = (ancien[0] or contact, ancien[1] or survit)
        return bilan

    def signaler_mort(self):
        """A life was lost: charge the species that touched or closed on the player in the last 3 s and went
        on their way. What vanished on contact was picked up: it is not a cause of death."""
        t = self.t or 0.
        vus = {}
        for espece, (contact, survit) in self._touches(t-3.).items():
            if survit:
                vus[espece] = contact
        for p, d, approche in self.voisins(4*CONTACT26):
            vus[p.espece] = vus.get(p.espece, False) or (d < CONTACT26 and approche > 0)
        for espece, contact in vus.items():
            self.especes.mort(espece, contact=contact)
        return len(vus)

    def signaler_gain(self):
        """The score rose: the species touched in the last 1.5 s pay, they are not dangers."""
        t = self.t or 0.
        vus = set(self._touches(t-1.5)) | {p.espece for p, _, _ in self.voisins(2*CONTACT26)}
        for espece in vus:
            self.especes.gain(espece)
        return len(vus)

    # -- what the model is told
    def entites(self, n=ENTITES26, garder=()):
        """Stable tracks worth naming: the player, the tracks in `garder` (a verb's target), then half of
        what moves (the nearest first) and half of what stands still (the rarest kinds first)."""
        avatar = self.piste(self.avatar) if self.avatar is not None else None
        candidates = [p for p in self.suivi.pistes if p.stable and not p.texte and not p.decor and p is not avatar]
        effectif = {}
        for p in candidates:
            effectif[p.espece] = effectif.get(p.espece, 0)+1

        def pres(p):
            return math.hypot(p.x-avatar.x, p.y-avatar.y) if avatar is not None else 0.

        places = n-(avatar is not None)
        choisies = [p for p in candidates if p.id in garder][:places]
        mobiles = sorted((p for p in candidates if p.vitesse >= 4. and p not in choisies),
                         key=lambda p: (not self.especes.danger(p.espece), pres(p), p.id))
        fixes = sorted((p for p in candidates if p.vitesse < 4. and p not in choisies),
                       key=lambda p: (not self.especes.bonus(p.espece), effectif.get(p.espece, 1), pres(p), p.id))
        moitie = (places-len(choisies)+1)//2
        prises = mobiles[:max(moitie, places-len(choisies)-len(fixes))]
        choisies += prises
        choisies += fixes[:places-len(choisies)]
        return ([avatar] if avatar is not None and avatar.perdu <= PERDU26 else [])+sorted(choisies, key=lambda p: p.id)

    def decrire(self, p):
        """One short measured line about a track."""
        x, y = self.mapper.analyse_vers_grille(p.x, p.y)
        forme = "round" if .68 <= p.plein <= .86 and .75 <= p.l/max(p.h, 1.) <= 1.33 else (
            "box" if p.plein > .86 else "shape")
        if p.vitesse < 4.:
            allure = "still"
        else:
            cap = (("right" if p.vx > 0 else "left") if abs(p.vx) > .4*p.vitesse else "")
            cap = "-".join(filter(None, (("down" if p.vy > 0 else "up") if abs(p.vy) > .4*p.vitesse else "", cap)))
            allure = f"moving {cap}"
        marque = " DANGER" if self.especes.danger(p.espece) else " SCORES" if self.especes.bonus(p.espece) else ""
        return f"E{p.id} {nom_couleur26(p.rgb)} {forme} at {x},{y} {allure}{marque}"

    @staticmethod
    def _lignes(pistes):
        """Fragments of text merged into lines, left to right: [[box, area, colour name]] in analysis pixels."""
        lignes = []
        for p in sorted((p for p in pistes if p.texte), key=lambda p: p.x):
            b = p.boite()
            for ligne in lignes:
                x0, y0, x1, y1 = ligne[0]
                if abs((y0+y1)/2-p.y) <= .6*max(p.h, y1-y0) and b[0]-x1 <= 3*max(p.h, y1-y0):
                    ligne[0] = (min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3]))
                    ligne[1] += p.aire
                    break
            else:
                lignes.append([b, p.aire, nom_couleur26(p.rgb)])
        return lignes

    def lignes(self):
        """Boxes, in native pixels, of what may be read: lines of text first (the HUD band before the rest),
        then the flat boxes that may carry a label."""
        boite = self.mapper.roi_analyse()
        haut = boite[3]-boite[1]
        calmes = [p for p in self.suivi.pistes if p.age >= AGE_STABLE26 and p.perdu == 0 and p.vitesse < 4.]
        lues = [l[0] for l in self._lignes(calmes)]
        lues.sort(key=lambda b: (not ((b[1]+b[3])/2 < boite[1]+haut*HUD26/ROWS26
                                      or (b[1]+b[3])/2 > boite[3]-haut*HUD26/ROWS26), b[1], b[0]))
        lues += [p.boite() for p in calmes if not p.texte and not p.decor and p.plein >= .55
                 and p.h <= .12*haut and p.l >= 1.5*p.h and p.l >= .04*(boite[2]-boite[0])]
        k = self.mapper.reduction
        return [(b[0]*k, b[1]*k, (b[2]+1)*k, (b[3]+1)*k) for b in lues]

    def regions_hud(self):
        """Boxes, in native pixels, where a HUD usually is: the top and bottom bands of the game area, and
        the bars that span it."""
        x0, y0, x1, y1 = self.mapper.roi
        bande = round((y1-y0)*HUD26/ROWS26)
        regions = [(x0, y0, x1, y0+bande), (x0, y1-bande, x1, y1)]
        k = self.mapper.reduction
        for p in self.suivi.pistes:
            if p.decor and p.perdu == 0 and p.h*k <= .2*(y1-y0) and p.l >= 3*p.h:
                b = p.boite()
                regions.append((max(x0, int(b[0]*k)), max(y0, int(b[1]*k)), min(x1, int((b[2]+1)*k)),
                                min(y1, int((b[3]+1)*k))))
        return regions

    def marques(self, mortes=()):
        """Set-of-mark candidates on a calm interface: contrasted boxes and lines of text, reading order.

        Returns [(k, box, (x, y) on the 0-999 grid, signature)] where box is (x0, y0, x1, y1) in analysis
        pixels; the marks whose signature is dead are left out."""
        boite = self.mapper.roi_analyse()
        mini_l, mini_h = .025*(boite[2]-boite[0]), .02*(boite[3]-boite[1])
        calmes = [p for p in self.suivi.pistes if p.stable and p.perdu == 0 and p.vitesse < 4. and not p.decor]
        boites = [(p.boite(), p.aire, nom_couleur26(p.rgb)) for p in calmes
                  if not p.texte and p.plein >= .55 and p.l >= mini_l and p.h >= mini_h]
        lignes = self._lignes(calmes)
        dedans = lambda a, b: a[0] >= b[0]-1 and a[1] >= b[1]-1 and a[2] <= b[2]+1 and a[3] <= b[3]+1
        candidates = boites+[tuple(l) for l in lignes if not any(dedans(l[0], b[0]) for b in boites)]
        retenues = []
        for b, aire, couleur in sorted(candidates, key=lambda c: -c[1]):
            x, y = self.mapper.analyse_vers_grille((b[0]+b[2])/2, (b[1]+b[3])/2)
            signature = (x//25, y//25, int(b[2]-b[0])//4, int(b[3]-b[1])//4, couleur)
            if signature not in mortes:
                retenues.append((b, (x, y), signature))
            if len(retenues) == MARQUES26:
                break
        retenues.sort(key=lambda r: (round(r[1][1]/40), r[1][0]))
        return [(k, b, xy, signature) for k, (b, xy, signature) in enumerate(retenues, 1)]

# ---- what is drawn for the model (never read back) ----

def _police26(corps):
    try:
        return ImageFont.load_default(size=corps)
    except TypeError:
        return ImageFont.load_default()


def vue26(natif, mapper, cote):
    """The game area of a native RGB array as a PIL picture whose long side is `cote` at most."""
    x0, y0, x1, y1 = mapper.roi
    k = natif.shape[1]/mapper.largeur
    zone = natif[int(y0*k):max(int(y0*k)+1, int(round(y1*k))), int(x0*k):max(int(x0*k)+1, int(round(x1*k)))]
    image = Image.fromarray(zone)
    if max(image.size) > cote:
        image.thumbnail((cote, cote), Image.Resampling.BILINEAR)
    elif max(image.size) < cote//2:
        f = min(3, cote//max(image.size))
        image = image.resize((image.width*f, image.height*f), Image.Resampling.NEAREST)
    return image


def surimprimer26(image, vision, *, mode, horizon=0., mortes=(), garder=()):
    """Draw at most two light layers on a copy of the picture shown to the model.

    mode "ui": numbered marks only. mode "realtime": identity tags, then one translucent layer (alpha 0.25)
    with a short velocity vector, the position expected after `horizon` seconds and the danger discs.
    mode "clean": nothing. Returns (picture, marks) where marks maps a mark number to its 0-999 position and
    its signature."""
    if mode == "clean":
        return image, {}
    l, h = image.size
    fond = image.convert("RGBA")
    net = ImageDraw.Draw(fond)
    corps = max(11, min(l, h)//34)
    police = _police26(corps)

    def pixel(x, y):
        gx, gy = vision.mapper.analyse_vers_grille(x, y)
        return gx*(l-1)/999., gy*(h-1)/999.

    def etiquette(boite, texte, couleur=(255, 255, 255, 255)):
        """A tag beside the box it names (above it, else under it), never on it."""
        x0, y0, x1, y1 = boite
        largeur, hauteur = corps*.62*len(texte)+3, corps+2
        x = max(0, min(l-largeur, x0))
        y = y0-hauteur-1 if y0-hauteur-1 >= 0 else min(h-hauteur, y1+1)
        net.rectangle([x, y, x+largeur, y+hauteur], fill=(0, 0, 0, 215))
        net.text((x+2, y), texte, fill=couleur, font=police)

    marques = {}
    if mode == "ui":
        for k, b, grille, signature in vision.marques(mortes):
            etiquette((*pixel(b[0], b[1]), *pixel(b[2], b[3])), f"[{k}]", (255, 255, 0, 255))
            marques[k] = (grille, signature)
        return fond.convert("RGB"), marques
    calque = Image.new("RGBA", fond.size, (0, 0, 0, 0))
    leger = ImageDraw.Draw(calque)
    echelle = (l-1)/max(1., (vision.mapper.roi_analyse()[2]-vision.mapper.roi_analyse()[0]))
    for p in vision.entites(garder=garder):
        x, y = pixel(p.x, p.y)
        moi = p.id == vision.avatar
        etiquette((*pixel(p.x-p.l/2, p.y-p.h/2), *pixel(p.x+p.l/2, p.y+p.h/2)), "YOU" if moi else f"E{p.id}",
                  (120, 255, 255, 255) if moi else (255, 255, 255, 255))
        if vision.especes.danger(p.espece):
            rayon = (max(p.l, p.h)/2+p.vitesse*.4)*echelle+6
            leger.ellipse([x-rayon, y-rayon, x+rayon, y+rayon], fill=(255, 0, 0, 64))
        if p.vitesse >= 8. and horizon > 0:
            fx, fy = pixel(*p.prevoir(horizon))
            leger.line([x, y, fx, fy], fill=(255, 255, 255, 64), width=2)
            rayon = max(3., max(p.l, p.h)*echelle/2)
            leger.ellipse([fx-rayon, fy-rayon, fx+rayon, fy+rayon], outline=(255, 255, 255, 64), width=2)
    return Image.alpha_composite(fond, calque).convert("RGB"), marques
