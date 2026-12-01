"""Phase 20 CPU perception: persistent objects, causal avatar identification and verified controls.

Everything works on a 160x100 colour grid of the frame, with no knowledge of any game:
  - a static background is estimated as the per-pixel median of frames spread over the last seconds;
  - what differs from it is split into connected bodies, tracked from frame to frame under stable identifiers;
  - the avatar is the body whose displacements are coherent per key (whatever direction each key gives, so
    remapped controls are handled) and that rests when no key is active;
  - the per-key mean displacement of the avatar is the table of verified controls.
A moving camera (most of the grid differs from the background) makes the tracker abstain.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


L20, H20 = 160, 100
SEUIL20 = 26             # colour distance from the background, 0..255 per channel
CAMERA20 = .30           # share of the grid above which the camera is considered moving
AIRE_MIN20 = 3
AIRE_MAX20 = .12         # a body larger than this share of the grid is scenery
CORPS_MAX20 = 24
PORTEE20 = 14.           # cells a body may travel between two frames and keep its identifier
PAS_MIN20 = .7           # cells: smaller displacements are rest
FOND_IMAGES20 = 9
FOND_ECART20 = .8        # seconds between two frames kept for the background
OUBLI20 = 1.2            # seconds a lost body keeps its identifier
OUBLI_AVATAR20 = 2.      # the avatar keeps its identifier a little longer (blinking, brief occlusion)
COULEUR20 = 70           # largest channel difference for a body to keep its identifier
ABSORPTION20 = 10.       # seconds of rest after which a body other than the avatar joins the background
FENETRE_TOUCHE20 = .21   # seconds before a frame pair that a key event still explains its displacement
REPOS20 = .7             # seconds without key event before a displacement counts as autonomous
VOTES_MIN20 = 3
COHERENCE20 = .7
HUD20 = .08              # top and bottom bands
COUPURE20 = .35          # seconds a whole-frame change must last before the background restarts
DOMINANT20 = .05         # share of the grid above which a colour is scenery, not an object
SAILLANT_MAX20 = .025    # largest share of the grid for a standing object (a glow doubles its area)
COMPACITE20 = .35        # filled share of its bounding box
CONTACT20 = 9.           # cells around the avatar within which a standing object counts as touched
MEMOIRE_CONTACT20 = 1.   # seconds a touch explains a score event or a death
HORLOGE20 = .6           # changes per second above which a HUD cell is a clock or a gauge, not a score
HORLOGE_TAU20 = 10.      # seconds of memory of that rate
SCENE_ECART20 = 3.       # seconds between two new scenes that count as progress


def grille20(cadre):
    """RGB uint8 array (100, 160, 3) of a PIL image or array, or None."""
    if cadre is None:
        return None
    if isinstance(cadre, np.ndarray):
        cadre = Image.fromarray(cadre)
    if cadre.width >= 2*L20:
        cadre = cadre.reduce(cadre.width//L20)      # box average first: cheap on a full-size frame
    return np.array(cadre.convert("RGB").resize((L20, H20), Image.Resampling.BILINEAR), dtype=np.uint8)


def corps20(masque, limite=CORPS_MAX20):
    """4-connected bodies of a boolean mask: (area, cx, cy, x0, y0, x1, y1), largest first.
    Row runs are merged with a union-find, so the cost follows the number of runs, not of pixels."""
    h, w = masque.shape
    bord = np.zeros((h, w+2), dtype=np.int8)
    bord[:, 1:-1] = masque
    pas = np.diff(bord, axis=1)
    ys, debuts = np.nonzero(pas == 1)
    fins = np.nonzero(pas == -1)[1]
    n = len(ys)
    if not n:
        return []
    ys, debuts, fins = ys.tolist(), debuts.tolist(), fins.tolist()
    parent = list(range(n))

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    haut, i = 0, 0                                  # first run of the previous row, current run
    while i < n:
        y = ys[i]
        j = i
        while j < n and ys[j] == y:
            j += 1
        k, fin_haut = haut, i
        if i and ys[i-1] == y-1:
            for r in range(i, j):
                while k < fin_haut and fins[k] <= debuts[r]:
                    k += 1
                m = k
                while m < fin_haut and debuts[m] < fins[r]:
                    a, b = racine(m), racine(r)
                    if a != b:
                        parent[b] = a
                    m += 1
        haut, i = i, j
    somme = {}
    for r in range(n):
        x0, x1, y = debuts[r], fins[r]-1, ys[r]
        longueur = x1-x0+1
        s = somme.get(racine(r))
        if s is None:
            somme[racine(r)] = [longueur, longueur*(x0+x1)/2, longueur*y, x0, y, x1, y]
        else:
            s[0] += longueur
            s[1] += longueur*(x0+x1)/2
            s[2] += longueur*y
            s[3], s[5], s[6] = min(s[3], x0), max(s[5], x1), y
    resultat = [(s[0], s[1]/s[0], s[2]/s[0], s[3], s[4], s[5], s[6]) for s in somme.values() if s[0] >= AIRE_MIN20]
    resultat.sort(reverse=True)
    return resultat[:limite]


def saillants20(image, limite=12):
    """Standing objects of one frame, with no memory: small compact blobs whose colour is rare on the frame,
    outside the HUD bands. Rows (x, y, area, colour, look-alikes) in grid cells, rarest look first."""
    q = (image >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    rare = np.bincount(code.ravel(), minlength=512)[code] < DOMINANT20*L20*H20
    bande = int(round(HUD20*H20))
    rare[:bande] = False
    rare[-bande:] = False
    lignes = []
    for aire, cx, cy, x0, y0, x1, y1 in corps20(rare, limite=96):
        large, haut = x1-x0+1, y1-y0+1
        if (aire > SAILLANT_MAX20*L20*H20 or aire < 4 or aire < COMPACITE20*large*haut
                or max(large, haut) > 4*min(large, haut)):
            continue
        zone = rare[y0:y1+1, x0:x1+1]
        lignes.append((cx, cy, aire, tuple(int(v) for v in image[y0:y1+1, x0:x1+1][zone].mean(axis=0))))
    if not lignes:
        return []
    couleurs = np.array([r[3] for r in lignes], dtype=np.int16)
    pareils = (np.abs(couleurs[:, None]-couleurs[None]).max(axis=2) <= 40).sum(axis=1)
    lignes = [(*r, int(n)) for r, n in zip(lignes, pareils)]
    lignes.sort(key=lambda r: (r[4], -r[2]))
    return lignes[:limite]


def proches20(a, b, ecart=40):
    return max(abs(x-y) for x, y in zip(a, b)) <= ecart


@dataclass
class Corps20:
    ident: int
    x: float
    y: float
    aire: float
    t: float
    ne: float
    vx: float = 0.
    vy: float = 0.
    vu: float = 0.
    couleur: tuple = (0, 0, 0)
    boite: tuple = (0, 0, 0, 0)
    bouge: float = 0.                               # last time it moved
    votes: dict = field(default_factory=dict)       # key -> [n, sum ux, sum uy, sum distance]
    sourd: dict = field(default_factory=dict)       # key -> key events with no displacement
    debuts: dict = field(default_factory=dict)      # key -> onsets of motion under that key
    dernier: tuple = None                           # displacement over the previous frame pair
    autonome: int = 0                               # onsets of motion with no key active
    repos: int = 0                                  # rests with no key active
    pas: int = 0

    def coherence(self):
        """(score, table): keys whose displacements agree, and their mean unit direction and step."""
        table, score = {}, 0.
        for touche, (n, ux, uy, d) in self.votes.items():
            if n < 2 or self.debuts.get(touche, 0) < 2:
                continue
            c = float(np.hypot(ux, uy))/n
            if c >= COHERENCE20:
                norme = float(np.hypot(ux, uy)) or 1.
                table[touche] = (ux/norme, uy/norme, d/n, n)
                score += n*c
        directions = [(a, b) for a, b, _, _ in table.values()]
        distinctes = any(a1*a2+b1*b2 < .5 for i, (a1, b1) in enumerate(directions) for a2, b2 in directions[i+1:])
        if not distinctes:
            return 0., {}                   # one direction whatever the key: a drift, not a controlled body
        score -= 1.5*self.autonome
        score += .25*min(self.repos, 8)
        return score, table


class Suivi20:
    """Persistent bodies, the avatar among them, and the controls verified on it."""

    def __init__(self):
        self.fond = None
        self.tampon = deque(maxlen=FOND_IMAGES20)
        self.t_tampon = -9.
        self.corps = {}
        self.suivant = 1
        self.touches = deque(maxlen=64)             # (t, key)
        self.avatar = None
        self.verrou = 0.
        self.camera = False
        self.t = None
        self.historique = deque(maxlen=160)         # (t, x, y) of the avatar on the 0..1 scale
        self.premier_plan = 0.
        self.coupure = 0.
        self.coupures = 0
        self.table = {}                             # key -> unit direction, kept across lives and cuts
        self.apparitions = {}                       # key -> bodies born right after it near the avatar
        self.image = None
        self.contacts = deque(maxlen=40)            # (t, colour) of standing objects within reach of the avatar
        self.gains = []                             # [colour, count]: looks whose touch preceded a score event
        self.pertes = []                            # [colour, count]: looks whose touch preceded a death
        self._cibles = (None, ())
        self.foule = -99.                           # last time two bodies moved on the same frame

    def touche(self, t, touches):
        """Record the keys active at time t (held at the observation, or just tapped)."""
        for k in touches or ():
            self.touches.append((float(t), str(k)))

    def _active(self, t0, t1):
        """The single key that explains a displacement seen between two frames. Keys recorded at a frame act
        from that frame on: those of the earlier frame of the pair count first, and the frame before it only
        when the earlier frame recorded none (a game that answers one frame late). Keys of the later frame
        never count. None when no key was active, "" when several were."""
        vues = {k for t, k in self.touches if t0-.01 <= t < t1-.01}
        if not vues:
            vues = {k for t, k in self.touches if t0-FENETRE_TOUCHE20 <= t < t0-.01}
        return next(iter(vues)) if len(vues) == 1 else (None if not vues else "")

    def _calme(self, t0, t1):
        return not any(t0-REPOS20 <= t < t1-.01 for t, _ in self.touches)

    def reinitialiser(self):
        self.__init__()

    def _fond(self, image, t):
        """Median background; tracked bodies are painted over with the current background first, so a body
        that rests is not absorbed (the avatar never, the others after ABSORPTION20 seconds)."""
        if self.fond is None:
            self.fond = image.astype(np.int16)
            self.tampon.append(image)
            self.t_tampon = t
            return
        if t-self.t_tampon < FOND_ECART20:
            return
        masque = image.copy()
        for c in self.corps.values():
            if c.ident == self.avatar or (c.bouge > c.ne and t-c.bouge < ABSORPTION20):
                x0, y0, x1, y1 = c.boite
                y0, y1, x0, x1 = max(0, y0-1), min(H20, y1+2), max(0, x0-1), min(L20, x1+2)
                masque[y0:y1, x0:x1] = self.fond[y0:y1, x0:x1].astype(np.uint8)
        self.tampon.append(masque)
        self.t_tampon = t
        if len(self.tampon) >= 3:
            self.fond = np.median(np.stack(self.tampon), axis=0).astype(np.int16)

    def _fantome(self, image, boite):
        """A body that is only the background's memory of something that left: the frame there now looks like
        its surroundings while the background does not. The background is healed on the spot."""
        x0, y0, x1, y1 = boite
        Y0, Y1, X0, X1 = max(0, y0-2), min(H20, y1+3), max(0, x0-2), min(L20, x1+3)
        aire, grande = (y1+1-y0)*(x1+1-x0), (Y1-Y0)*(X1-X0)
        if grande <= aire:
            return False

        def contraste(a):
            dedans = a[y0:y1+1, x0:x1+1].reshape(-1, 3).astype(np.float64)
            autour = (a[Y0:Y1, X0:X1].reshape(-1, 3).astype(np.float64).sum(0)-dedans.sum(0))/(grande-aire)
            return float(np.abs(dedans.mean(0)-autour).max())

        maintenant, avant = contraste(image), contraste(self.fond)
        if avant > .6*SEUIL20 and maintenant < .4*avant:
            self.fond[y0:y1+1, x0:x1+1] = image[y0:y1+1, x0:x1+1]
            for ancienne in self.tampon:
                ancienne[y0:y1+1, x0:x1+1] = image[y0:y1+1, x0:x1+1]
            return True
        return False

    def observer(self, cadre, t):
        """Update with the frame at game time t; returns the bodies seen on it."""
        image = grille20(cadre)
        if image is None:
            return []
        t = float(t)
        self.image = image
        if self.fond is None:
            self._fond(image, t)
        ecart = np.abs(image.astype(np.int16)-self.fond).max(axis=2) > SEUIL20
        self.premier_plan = float(ecart.mean())
        self.camera = self.premier_plan > CAMERA20
        precedent, self.t = self.t, t
        if self.camera:
            # A cut (menu to game, new level) or a scrolling camera: restart the background from this frame
            # once the change lasts; a scrolling camera keeps coming back here and the tracker abstains.
            self.coupure = self.coupure or t
            if t-self.coupure >= COUPURE20:
                self.fond = image.astype(np.int16)
                self.tampon.clear()
                self.tampon.append(image)
                self.t_tampon, self.coupure = t, 0.
                self.corps.clear()
                self.avatar = None
                self.coupures += 1
                self.touches.clear()
            return []
        self.coupure = 0.
        vus = []
        libres = dict(self.corps)
        for aire, cx, cy, x0, y0, x1, y1 in corps20(ecart):
            if aire > AIRE_MAX20*L20*H20:
                continue
            zone = ecart[y0:y1+1, x0:x1+1]
            couleur = tuple(int(v) for v in image[y0:y1+1, x0:x1+1][zone].mean(axis=0))
            proche, distance = None, PORTEE20
            for c in libres.values():
                d = float(np.hypot(c.x-cx, c.y-cy))
                if (d < distance and .4 <= (aire+2)/(c.aire+2) <= 2.5
                        and max(abs(a-b) for a, b in zip(c.couleur, couleur)) <= COULEUR20):
                    proche, distance = c, d
            if proche is None:
                if self._fantome(image, (x0, y0, x1, y1)):
                    continue
                c = Corps20(self.suivant, cx, cy, aire, t, t, vu=t, couleur=couleur, boite=(x0, y0, x1, y1),
                            bouge=t)
                self.suivant += 1
                self.corps[c.ident] = c
                self._naissance(c, t)
            else:
                c = proche
                libres.pop(c.ident)
                dt = max(1e-3, t-c.t)
                dx, dy = cx-c.x, cy-c.y
                if precedent is not None and t-c.t < .65:
                    self._voter(c, dx, dy, c.t, t)
                    c.vx, c.vy = dx/dt, dy/dt
                if np.hypot(dx, dy) >= PAS_MIN20:
                    c.bouge = t
                c.x, c.y, c.aire, c.t, c.vu, c.couleur = cx, cy, .5*c.aire+.5*aire, t, t, couleur
                c.boite = (x0, y0, x1, y1)
            vus.append(c)
        for c in libres.values():
            if t-c.vu > (OUBLI_AVATAR20 if c.ident == self.avatar else OUBLI20):
                self.corps.pop(c.ident, None)
        if sum(1 for c in vus if c.bouge == t and c.ne < t) >= 2:
            self.foule = t
        self._elire(t)
        self._fond(image, t)
        a = self.corps.get(self.avatar)
        if a is not None and a.vu == t:
            self.historique.append((t, a.x/L20, a.y/H20))
            for x, y, _, couleur, _ in self._saillants(t):
                if np.hypot(x-a.x, y-a.y) < CONTACT20:
                    self.contacts.append((t, couleur))
        return vus

    # ------------------------------------------------------------------ standing objects

    def _saillants(self, t):
        """Standing objects of the current frame that are neither the avatar nor a body in motion."""
        if self._cibles[0] != t:
            a = self.corps.get(self.avatar)
            mobiles = [c for c in self.corps.values() if c.vu == t and (c is a or t-c.bouge < 1.)]
            self._cibles = (t, tuple(r for r in saillants20(self.image) if not any(
                c.boite[0]-2 <= r[0] <= c.boite[2]+2 and c.boite[1]-2 <= r[1] <= c.boite[3]+2 for c in mobiles)))
        return self._cibles[1]

    @staticmethod
    def _compte(memoire, couleur):
        return next((n for c, n in memoire if proches20(c, couleur)), 0)

    def _crediter(self, memoire, t):
        vues = []
        for instant, couleur in self.contacts:
            if t-MEMOIRE_CONTACT20 <= instant <= t and not any(proches20(couleur, c) for c in vues):
                vues.append(couleur)
        for couleur in vues:
            for ligne in memoire:
                if proches20(ligne[0], couleur):
                    ligne[1] += 1
                    break
            else:
                if len(memoire) < 12:
                    memoire.append([couleur, 1])

    def recompense(self, t):
        """A score event at time t: the looks of the standing objects the avatar just touched earn credit."""
        self._crediter(self.gains, float(t))

    def dommage(self, t):
        """A death at time t: the looks of the standing objects the avatar just touched are held dangerous."""
        self._crediter(self.pertes, float(t))

    def cibles(self, limite=8):
        """Standing objects worth walking to: (x, y, area, credit) on the 0..1 scale. Looks whose touch earned
        score come first, then the rarest looks, then the nearest; looks that killed more often than they paid
        are left out."""
        if self.image is None or self.t is None or self.camera:
            return []
        a = self.corps.get(self.avatar)
        lignes = []
        for x, y, aire, couleur, pareils in self._saillants(self.t):
            gain, perte = self._compte(self.gains, couleur), self._compte(self.pertes, couleur)
            if perte > gain:
                continue
            distance = 0. if a is None else float(np.hypot(x-a.x, y-a.y))
            lignes.append((-gain, pareils, distance, x, y, aire))
        lignes.sort()
        return [(round(x/L20, 3), round(y/H20, 3), round(aire/(L20*H20), 4), -g) for g, _, _, x, y, aire in lignes[:limite]]

    def _naissance(self, c, t):
        a = self.corps.get(self.avatar)
        if a is None or a is c:
            return
        touche = self._active(t-.3, t)
        if touche and np.hypot(a.x-c.x, a.y-c.y) < 14:
            self.apparitions[touche] = self.apparitions.get(touche, 0)+1

    def _voter(self, c, dx, dy, t0, t1):
        """Causal evidence comes from onsets: a body at rest (or heading elsewhere) that starts moving while
        exactly one key is active. Motion that merely continues confirms a key only if that key started it,
        so a body in uniform motion never collects votes."""
        d = float(np.hypot(dx, dy))
        bouge = d >= PAS_MIN20
        avant, c.dernier = c.dernier, ((dx, dy) if bouge else (0., 0.))
        if avant is None:
            return
        c.pas += 1
        touche = self._active(t0, t1)
        norme = float(np.hypot(*avant))
        bougeait = norme >= PAS_MIN20
        if not bouge:
            if touche and not bougeait:
                c.sourd[touche] = c.sourd.get(touche, 0)+1
            elif touche is None and not bougeait:
                c.repos += 1
            return
        depart = not bougeait or (avant[0]*dx+avant[1]*dy)/(norme*d) < .5
        if depart and touche is None:
            c.autonome += 1
        elif touche and (depart or c.debuts.get(touche)):
            v = c.votes.setdefault(touche, [0, 0., 0., 0.])
            v[0] += 1
            v[1] += dx/d
            v[2] += dy/d
            v[3] += d
            if depart:
                c.debuts[touche] = c.debuts.get(touche, 0)+1

    def _hud(self, c):
        return c.y < HUD20*H20 or c.y > (1-HUD20)*H20

    def _elire(self, t):
        meilleur, score_max, second = None, 0., 0.
        for c in self.corps.values():
            if self._hud(c) or sum(v[0] for v in c.votes.values()) < VOTES_MIN20+1:
                continue
            score, table = c.coherence()
            if sum(v[3] for v in table.values()) < VOTES_MIN20+2:
                continue                    # too few votes on the coherent keys: could be a blinking element
            if score > score_max:
                meilleur, second, score_max = c, score_max, score
            elif score > second:
                second = score
        actuel = self.corps.get(self.avatar)
        if meilleur is not None and score_max >= 2.5 and score_max >= 1.3*second:
            fige = actuel is not None and t-actuel.bouge > 2.5 and t-meilleur.bouge < .6
            if (actuel is None or meilleur.ident == self.avatar or fige
                    or score_max >= 1.5*actuel.coherence()[0]):
                self.avatar, self.verrou = meilleur.ident, t
                for touche, (ux, uy, _, _) in meilleur.coherence()[1].items():
                    self.table[touche] = (ux, uy)
        elif actuel is None or t-actuel.vu > .9:
            self.avatar = self._reconnaitre()
            if self.avatar is not None:
                self.verrou = t

    def _reconnaitre(self):
        """After a death or a cut, the body that again answers a known key in its known direction."""
        choix, meilleur = None, 0
        for c in self.corps.values():
            if self._hud(c) or c.autonome:
                continue
            accord = 0
            for touche, (n, ux, uy, _) in c.votes.items():
                connu = self.table.get(touche)
                if connu is None or not c.debuts.get(touche):
                    continue
                if (ux*connu[0]+uy*connu[1])/n >= .8:
                    accord += n
                else:
                    accord = -99
            if accord >= 2 and accord > meilleur:
                choix, meilleur = c.ident, accord
        return choix

    # -- read-only views -----------------------------------------------------------------------------------
    def mobiles(self):
        """Boxes (x0, y0, x1, y1) of the bodies that moved on the current frame."""
        return [c.boite for c in self.corps.values() if c.bouge == self.t and c.ne < self.t]

    def temps_reel(self):
        """True while the world moves by itself: two bodies moved on one frame in the last five seconds."""
        return self.t is not None and self.t-self.foule < 5.

    def position(self):
        """(x, y) of the avatar on the 0..1 scale when it is tracked on the current frame, else None."""
        a = self.corps.get(self.avatar)
        if a is None or self.camera or self.t is None:
            return None
        return (a.x/L20, a.y/H20) if self.t-a.vu <= .45 else None

    def position_a(self, t, tolerance=.26):
        """Recorded avatar position nearest to game time t, or None."""
        proche = min(self.historique, key=lambda p: abs(p[0]-t), default=None)
        return None if proche is None or abs(proche[0]-t) > tolerance else proche[1:]

    def controles(self):
        """Verified controls: key -> {effect, dx, dy, step, n}; steps on the 0..1 scale of the frame width."""
        a = self.corps.get(self.avatar)
        table = {k: {"effect": "moved_avatar", "dx": round(ux, 2), "dy": round(uy, 2)}
                 for k, (ux, uy) in self.table.items()}
        if a is not None:
            for touche, (ux, uy, pas, n) in a.coherence()[1].items():
                table[touche] = {"effect": "moved_avatar", "dx": round(ux, 2), "dy": round(uy, 2),
                                 "step": round(pas/L20, 3), "n": n}
            for touche, n in a.sourd.items():
                if touche not in table and n >= 3 and a.votes.get(touche, [0])[0] == 0:
                    table[touche] = {"effect": "no_op", "n": n}
        for touche, n in self.apparitions.items():
            if n >= 2 and touche not in table:
                table[touche] = {"effect": "spawned_object", "n": n}
        return table

    def objets(self, limite=8):
        """Bodies other than the avatar seen on the current frame: (id, x, y, vx, vy, area, distance, ttc) on
        the 0..1 scale (velocities per second), nearest to the avatar first; ttc is None unless approaching."""
        a = self.corps.get(self.avatar)
        lignes = []
        for c in self.corps.values():
            if c.ident == self.avatar or self.t is None or c.vu != self.t or self._hud(c):
                continue
            x, y, vx, vy = c.x/L20, c.y/H20, c.vx/L20, c.vy/H20
            distance = ttc = None
            if a is not None:
                rx, ry = a.x/L20-x, a.y/H20-y
                distance = float(np.hypot(rx, ry))
                rvx, rvy = vx-a.vx/L20, vy-a.vy/H20
                approche = (rx*rvx+ry*rvy)/max(distance, 1e-6)
                if approche > .02:
                    ttc = round(distance/approche, 2)
            lignes.append((c.ident, round(x, 3), round(y, 3), round(vx, 3), round(vy, 3),
                           round(c.aire/(L20*H20), 4), None if distance is None else round(distance, 3), ttc))
        lignes.sort(key=lambda r: (r[6] is None, r[6] or 0., -r[5]))
        return lignes[:limite]

    def bilan(self):
        a = self.corps.get(self.avatar)
        return {"avatar": self.avatar, "score": None if a is None else round(a.coherence()[0], 2),
                "corps": len(self.corps), "camera": self.camera, "premier_plan": round(self.premier_plan, 3),
                "controles": self.controles(), "positions": len(self.historique),
                "gains": [[list(c), n] for c, n in self.gains[:6]], "pertes": [[list(c), n] for c, n in self.pertes[:6]]}


class Progres20:
    """Game-agnostic progress events. A score-like event is a change in a cell of the HUD bands that does not
    beat like a clock or a gauge (cells changing more than HORLOGE20 times a second are ignored) and that no
    moving body is crossing. A coarse
    scene layout never seen before counts for half, at most once every SCENE_ECART20 seconds, so a scrolling
    camera cannot pass for progress. Rates over a window compare two ways of playing."""

    COLONNES = 16

    def __init__(self):
        self.hud = None
        self.t = None
        self.frequence = np.zeros(2*self.COLONNES)
        self.scenes = set()
        self.derniere_scene = -1e9
        self.evenements = deque(maxlen=900)         # (t, weight)
        self.scores = deque(maxlen=900)             # times of the score-like events

    def observer(self, image, t, mobiles=()):
        """Returns True when this frame carries a score-like event. `mobiles` are the boxes of the bodies that
        moved on this frame: a body crossing a HUD band changes it without scoring."""
        if image is None:
            return False
        t = float(t)
        bande = int(round(HUD20*H20))
        hud = np.concatenate((image[:bande], image[-bande:])).astype(np.int16)
        score = False
        if self.hud is not None and t > self.t:
            dt = t-self.t
            change = np.abs(hud-self.hud).max(axis=2) > 40
            cases = change.reshape(2, bande, self.COLONNES, L20//self.COLONNES).mean(axis=(1, 3)).ravel() > .04
            libres = self.frequence < HORLOGE20
            pas = L20//self.COLONNES
            for x0, y0, x1, y1 in mobiles:
                gauche, droite = max(0, (x0-2)//pas), min(self.COLONNES-1, (x1+2)//pas)
                if y0-2 < bande:
                    libres[gauche:droite+1] = False
                if y1+2 >= H20-bande:
                    libres[self.COLONNES+gauche:self.COLONNES+droite+1] = False
            score = bool((cases & libres).any())
            self.frequence += min(1., dt/HORLOGE_TAU20)*(cases/dt-self.frequence)
            if score:
                self.evenements.append((t, 1.))
                self.scores.append(t)
        self.hud, self.t = hud, t
        coeur = image[bande:H20-bande]
        hauteur = coeur.shape[0]//4*4
        moyenne = coeur[:hauteur].reshape(4, hauteur//4, 8, L20//8, 3).mean(axis=(1, 3))
        cle = (moyenne.astype(np.uint8) >> 5).tobytes()
        if cle not in self.scenes and len(self.scenes) < 4000:
            self.scenes.add(cle)
            if t-self.derniere_scene >= SCENE_ECART20:
                self.derniere_scene = t
                self.evenements.append((t, .5))
        return score

    def taux(self, t0, t1):
        """Weighted events per minute between two game times."""
        duree = max(1e-6, t1-t0)
        return 60.*sum(p for t, p in self.evenements if t0 <= t <= t1)/duree

    def taux_score(self, t0, t1):
        """Score-like events per minute between two game times."""
        return 60.*sum(1 for t in self.scores if t0 <= t <= t1)/max(1e-6, t1-t0)
