"""Tile worlds for Phase 26B: the lattice, what each tile is believed to be, exact solvers, verified steps.

Nothing here knows a game. A lattice is read off the picture (autocorrelation of its edges) and off the
strides of whatever the keys move. Tiles are told apart by their look only; what a look does (blocks, moves
when pushed, is taken, moves by itself, leads elsewhere) is counted from the steps actually played, never
assumed. Plans are exact searches over what was counted, played a few verified steps at a time.
"""
from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np

PAS_MIN26B = 6.                  # analysis pixels: no lattice finer than this is trusted
PIC26B = .22                     # normalised autocorrelation a lag must reach to be a period
LOOK26B = 34                     # colour distance (per channel maximum) under which two tile centres look alike
TYPE26B = 24                     # and under which two whole tiles are the same archetype
SALLE26B = .45                   # share of the tiles that changed at once: another room
CALME_SALLE26B = .03             # share of changed pixels under which two frames are the same still picture
ITEMS26B = 6                     # things to pick up a plan may carry at once
NOEUDS26B = 20000                # states a search may open
TRONCON26B = 5                   # verified steps played before the plan is looked at again
PRUDENCE26B = 3                  # tiles (Manhattan) from something that moves by itself: one step at a time
SENS26B = {"ArrowLeft": (0, -1), "ArrowRight": (0, 1), "ArrowUp": (-1, 0), "ArrowDown": (1, 0),
           "a": (0, -1), "d": (0, 1), "w": (-1, 0), "s": (1, 0)}
VOISINS26B = ((0, 1), (1, 0), (0, -1), (-1, 0))


# ---- the lattice ----

@dataclass(frozen=True)
class Trame26b:
    tw: float
    th: float
    ox: float                    # analysis pixels of the lattice's top left corner
    oy: float
    lignes: int
    colonnes: int
    source: str                  # "fft", "stride" or "fft+stride"

    def cellule(self, x, y):
        return int((y-self.oy)//self.th), int((x-self.ox)//self.tw)

    def centre(self, r, c):
        return self.ox+(c+.5)*self.tw, self.oy+(r+.5)*self.th

    def dedans(self, r, c):
        return 0 <= r < self.lignes and 0 <= c < self.colonnes


def _periode26b(auto, mini, maxi):
    """Period of a signal from its autocorrelation: the smallest strong lag (the others are its multiples)."""
    if len(auto) < 4 or auto[0] <= 0:
        return None
    a = auto/auto[0]
    maxi = int(min(maxi, len(a)-2))
    pics = [k for k in range(max(2, int(mini)), maxi) if a[k] >= a[k-1] and a[k] >= a[k+1] and a[k] >= PIC26B]
    if not pics:
        return None
    fort = max(a[k] for k in pics)
    k = next(k for k in pics if a[k] >= .8*fort)
    courbure = a[k-1]-2*a[k]+a[k+1]
    return k+(.5*(a[k-1]-a[k+1])/courbure if courbure else 0.), float(a[k])


def _lignes26b(profil):
    """Edges that cross the picture: (position, weight) of the peaks of an edge profile, centred on their
    plateau (a drawn line gives two edges one pixel apart, a step between two colours gives one)."""
    n = len(profil)
    if n < 8 or float(profil.max()) <= 0:
        return []
    seuil = .25*float(profil.max())
    pics, i = [], 0
    while i < n:
        if profil[i] >= seuil and profil[i] >= profil[max(0, i-2):i+3].max():
            a, b = max(0, i-2), min(n, i+3)
            poids = profil[a:b]
            pics.append((float((np.arange(a, b)*poids).sum()/poids.sum())+.5, float(profil[i])))
            i += 3
        else:
            i += 1
    return pics


def _ajuster26b(pics, pas, longueur):
    """(pitch, offset) of the lattice the edges sit on, near the pitch the autocorrelation gave.

    The pitch and the offset that explain the most edge weight within a pixel, then a least-squares line
    through the edges they explain: tenths of a pixel, which a comb of rounded teeth cannot give."""
    if len(pics) < 3:
        return None
    x = np.array([p[0] for p in pics])
    w = np.array([p[1] for p in pics])
    meilleur = None
    for p in np.arange(max(PAS_MIN26B, pas-1.5), pas+1.55, .1):
        for o in x % p:
            reste = (x-o+p/2) % p-p/2
            dedans = np.abs(reste) <= 1.
            score = float(w[dedans].sum())
            if meilleur is None or score > meilleur[0]+1e-6:
                meilleur = (score, float(p), float(o), dedans)
    score, p, o, dedans = meilleur
    rangs = np.rint((x[dedans]-o)/p)
    if len(set(rangs.tolist())) < 3 or score < .4*float(w.sum()):
        return None
    A = np.stack((rangs, np.ones_like(rangs)), axis=1)*np.sqrt(w[dedans])[:, None]
    (p, o), *_ = np.linalg.lstsq(A, x[dedans]*np.sqrt(w[dedans]), rcond=None)
    if not PAS_MIN26B <= p <= longueur/3:
        return None
    return float(p), float(o % p), int(len(set(rangs.tolist())))


def trame_fft26b(gris, boite):
    """Lattice of a tiled picture: autocorrelation of its Sobel edges along each axis (the zero-frequency
    line of their 2-D spectrum: long lines add up, the edges of small things do not), phase on the comb that
    collects the most edge energy. An axis the picture says nothing clear about takes the other's pitch:
    tiles are square."""
    x0, y0, x1, y1 = (int(v) for v in boite)
    zone = gris[y0:y1, x0:x1].astype(np.float32)
    h, l = zone.shape
    if h < 4*PAS_MIN26B or l < 4*PAS_MIN26B:
        return None
    gx, gy = np.zeros_like(zone), np.zeros_like(zone)
    gx[:, 1:-1] = np.abs(zone[:, 2:]-zone[:, :-2])
    gy[1:-1, :] = np.abs(zone[2:, :]-zone[:-2, :])
    periodes, profils = [], []
    for g, axe in ((gx, 1), (gy, 0)):
        spectre = np.fft.rfft2(g-g.mean())
        if axe == 1:
            ligne = spectre[0, :]
            lags = np.fft.irfft(ligne.real**2+ligne.imag**2, n=l)
        else:
            ligne = spectre[:, 0]
            lags = np.fft.ifft(ligne.real**2+ligne.imag**2).real
        longueur = l if axe == 1 else h
        periodes.append(_periode26b(lags[:longueur//2], PAS_MIN26B, longueur/3))
        profils.append(g.sum(axis=0 if axe == 1 else 1))
    if periodes[0] is None and periodes[1] is None:
        return None
    fort = max((p for p in periodes if p is not None), key=lambda p: p[1])[0]
    mesures = []
    for periode, profil, longueur in zip(periodes, profils, (l, h)):
        pics = _lignes26b(profil)
        essais = ([periode[0]] if periode is not None and abs(periode[0]-fort) <= .15*fort else [])+[fort]
        ajustes = [x for x in (_ajuster26b(pics, float(p), longueur) for p in essais) if x is not None]
        if not ajustes:
            return None
        mesures.append(max(ajustes, key=lambda x: x[2])[:2])
    (tw, ox), (th, oy) = mesures
    if abs(tw-th) > .12*max(tw, th):                         # tiles are square, or this is not a lattice
        return None
    colonnes, lignes = int((l-ox+.5)//tw), int((h-oy+.5)//th)
    if colonnes < 4 or lignes < 3:
        return None
    return Trame26b(tw, th, x0+ox, y0+oy, lignes, colonnes, "fft")


def deplacement26b(avant, apres, boite, seuil=18):
    """What one key press moved between two still frames: (dx, dy, x, y) of the thing that jumped, or None.

    A thing that jumps by more than its own size leaves two equal changed patches; the vector between them
    is its stride, whatever the walls look like."""
    x0, y0, x1, y1 = (int(v) for v in boite)
    change = np.abs(apres[y0:y1, x0:x1].astype(np.int16)-avant[y0:y1, x0:x1]) >= seuil

    def plages(profil):
        actif = np.flatnonzero(profil)
        if not len(actif):
            return []
        coupes = np.flatnonzero(np.diff(actif) > 1)
        debuts = np.concatenate(([actif[0]], actif[coupes+1]))
        fins = np.concatenate((actif[coupes], [actif[-1]]))
        return [(int(a), int(b)+1) for a, b in zip(debuts, fins)]

    px, py = plages(change.any(axis=0)), plages(change.any(axis=1))
    for a, b, horizontal in ((px, py, True), (py, px, False)):
        if len(a) == 2 and len(b) == 1 and abs((a[0][1]-a[0][0])-(a[1][1]-a[1][0])) <= 2:
            pas = a[1][0]-a[0][0]
            if pas >= PAS_MIN26B:
                milieu = (b[0][0]+b[0][1])/2
                centres = [(p[0]+p[1])/2 for p in a]
                # the patch that now holds the thing is the one whose pixels differ from the old background
                if horizontal:
                    return float(pas), 0., [x0+c for c in centres], y0+milieu
                return 0., float(pas), x0+milieu, [y0+c for c in centres]
    return None


class Foulee26b:
    """Step-stride estimator: the lattice of whatever the keys move, walls or no walls."""

    def __init__(self, tolerance=1.):
        self.tolerance = max(1., tolerance)
        self.pas = {0: [], 1: []}                            # axis -> strides seen
        self.ancre = None                                    # a centre the mover was seen at

    def noter(self, dx, dy, x, y):
        for axe, d in ((1, abs(dx)), (0, abs(dy))):
            if d >= PAS_MIN26B:
                self.pas[axe].append(d)
        self.ancre = (x, y)

    def _maille(self, valeurs):
        if not valeurs:
            return None
        base = min(valeurs)
        if any(abs(v/base-round(v/base))*base > self.tolerance for v in valeurs):
            return None
        return float(np.mean([v/round(v/base) for v in valeurs]))

    def maille(self):
        """(tw, th) once at least three strides agree on one pitch; an axis never walked takes the other's."""
        if len(self.pas[0])+len(self.pas[1]) < 3:
            return None
        if (self.pas[1] and self._maille(self.pas[1]) is None) or (self.pas[0] and self._maille(self.pas[0]) is None):
            return None                                      # strides that fit no pitch: a glide, not a grid
        tw, th = self._maille(self.pas[1]), self._maille(self.pas[0])
        if tw and th and abs(max(tw, th)/min(tw, th)-round(max(tw, th)/min(tw, th)))*min(tw, th) <= self.tolerance:
            tw = th = min(tw, th)                            # one axis only saw jumps of several tiles
        return (tw or th), (th or tw)

    def trame(self, boite, fft=None):
        maille = self.maille()
        if maille is None or self.ancre is None:
            return fft
        tw, th = maille
        x0, y0, x1, y1 = boite
        if fft is not None and abs(fft.tw-tw) <= self.tolerance and abs(fft.th-th) <= self.tolerance:
            return Trame26b(fft.tw, fft.th, fft.ox, fft.oy, fft.lignes, fft.colonnes, "fft+stride")
        ox = x0+((self.ancre[0]-tw/2-x0) % tw)
        oy = y0+((self.ancre[1]-th/2-y0) % th)
        ox, oy = (ox-tw if ox-x0 > tw-1. else ox), (oy-th if oy-y0 > th-1. else oy)
        colonnes, lignes = int((x1-ox+.5)//tw), int((y1-oy+.5)//th)
        if colonnes < 2 or lignes < 2:
            return fft
        return Trame26b(tw, th, ox, oy, lignes, colonnes, "stride")


# ---- what the tiles are believed to be ----

class Croyance26b:
    """Beta-binomial counters: (successes, trials) of a fact about a look, never a rigid flag."""

    def __init__(self):
        self.comptes = {}

    def noter(self, cle, succes, poids=1):
        s, n = self.comptes.get(cle, (0, 0))
        self.comptes[cle] = (s+(poids if succes else 0), n+poids)

    def essais(self, cle):
        return self.comptes.get(cle, (0, 0))[1]

    def p(self, cle, a=1., b=1.):
        s, n = self.comptes.get(cle, (0, 0))
        return (s+a)/(n+a+b)

    def oublier(self, cle):
        self.comptes.pop(cle, None)


@dataclass
class Lecture26b:
    types: np.ndarray            # (R, C) archetype of every tile
    centres: np.ndarray          # (R, C, 3) mean colour of the middle of every tile
    t: float = 0.


class Tuiles26b:
    """Reads the tiles of a frame and names their archetypes (ring and centre colours, 2 px trimmed)."""

    def __init__(self, reduction=1):
        self.marge = max(1, int(round(2/max(1, reduction))))
        self.centroides = np.zeros((0, 6), np.float32)

    def lire(self, rgb, trame, t=0.):
        R, C = trame.lignes, trame.colonnes
        somme = np.zeros((rgb.shape[0]+1, rgb.shape[1]+1, 3), np.int64)
        somme[1:, 1:] = rgb.astype(np.int64).cumsum(0).cumsum(1)
        xs = np.clip(np.rint(trame.ox+np.arange(C+1)*trame.tw).astype(int), 0, rgb.shape[1])
        ys = np.clip(np.rint(trame.oy+np.arange(R+1)*trame.th).astype(int), 0, rgb.shape[0])
        m = self.marge if min(trame.tw, trame.th) >= 4*self.marge+2 else 0
        xa, xb, ya, yb = xs[:-1]+m, np.maximum(xs[:-1]+m+1, xs[1:]-m), ys[:-1]+m, np.maximum(ys[:-1]+m+1, ys[1:]-m)
        cx, cy = np.maximum(1, ((xb-xa)*3)//10), np.maximum(1, ((yb-ya)*3)//10)
        xc, xd, yc, yd = xa+cx, np.maximum(xa+cx+1, xb-cx), ya+cy, np.maximum(ya+cy+1, yb-cy)

        def boites(y0, y1, x0, x1):
            total = (somme[y1[:, None], x1[None, :]]-somme[y0[:, None], x1[None, :]]
                     - somme[y1[:, None], x0[None, :]]+somme[y0[:, None], x0[None, :]])
            return total, ((y1-y0)[:, None]*(x1-x0)[None, :])[..., None]

        plein, n_plein = boites(ya, yb, xa, xb)
        coeur, n_coeur = boites(yc, yd, xc, xd)
        centres = coeur/n_coeur
        anneaux = (plein-coeur)/np.maximum(1, n_plein-n_coeur)
        descripteurs = np.concatenate((anneaux, centres), axis=2).reshape(-1, 6).astype(np.float32)
        types = np.zeros(len(descripteurs), np.int32)
        for i, d in enumerate(descripteurs):
            if len(self.centroides):
                ecarts = np.abs(self.centroides-d).max(axis=1)
                k = int(ecarts.argmin())
                if ecarts[k] <= TYPE26B:
                    types[i] = k
                    continue
            self.centroides = np.vstack((self.centroides, d[None, :]))
            types[i] = len(self.centroides)-1
        return Lecture26b(types.reshape(R, C), centres.astype(np.float32), t)


def memes26b(a, b, seuil=LOOK26B):
    return float(np.abs(np.asarray(a, np.float32)-np.asarray(b, np.float32)).max()) <= seuil


# ---- exact solvers ----

def bfs_masque26b(voisins, depart, buts, items=(), portes=None, limite=NOEUDS26B):
    """Shortest walk over (place, items held): `voisins(n)` yields the places next to n; `items` are places
    whose first visit sets a bit; `portes` maps a place to the bits it needs. Returns the places walked."""
    items = list(items)[:ITEMS26B]
    bit = {n: 1 << i for i, n in enumerate(items)}
    portes = portes or {}
    buts = buts if callable(buts) else (lambda n, m, _b=frozenset(buts): n in _b)
    masque0 = bit.get(depart, 0)
    parents = {(depart, masque0): None}
    file = deque([(depart, masque0)])
    while file:
        etat = file.popleft()
        n, m = etat
        if buts(n, m) and etat != (depart, masque0):
            chemin = []
            while etat is not None:
                chemin.append(etat[0])
                etat = parents[etat]
            return chemin[::-1]
        if len(parents) >= limite:
            break
        for v in voisins(n):
            besoin = portes.get(v, 0)
            if besoin and not (m & besoin if besoin > 0 else m):
                continue
            suite = (v, m | bit.get(v, 0))
            if suite not in parents:
                parents[suite] = etat
                file.append(suite)
    return None


class Sokoban26b:
    """Push-space IDA* on bitboards: a state is (boxes, the part of the floor the pusher can reach).

    Dead squares come from a reverse flood of pulls from the goals; a push that freezes a box in a 2x2 block
    off a goal is cut before it is expanded; states are remembered by a 64-bit Zobrist key."""

    def __init__(self, libre, cibles, lignes, colonnes, graine=26):
        self.R, self.C, self.L = lignes, colonnes, colonnes+2
        self.libre = self._masque(libre)
        self.cibles = self._masque(cibles) & self.libre
        self.pas = (1, self.L, -1, -self.L)                   # right, down, left, up as bit shifts
        self.sens = ((0, 1), (1, 0), (0, -1), (-1, 0))
        alea = np.random.default_rng(graine)
        n = (lignes+2)*self.L
        self.zc = [int(x) for x in alea.integers(1, 2**63-1, n, dtype=np.int64)]
        self.za = [int(x) for x in alea.integers(1, 2**63-1, n, dtype=np.int64)]
        self.morts = self._morts()
        self.distances = [self._distances(b) for b in self._bits(self.cibles)]
        self.noeuds = 0
        self._h_vus = {}

    def bit(self, r, c):
        return 1 << ((r+1)*self.L+c+1)

    def case(self, b):
        i = b.bit_length()-1
        return i//self.L-1, i % self.L-1

    def _masque(self, cases):
        m = 0
        for r, c in cases:
            m |= self.bit(r, c)
        return m

    @staticmethod
    def _decaler(m, d):
        return m << d if d > 0 else m >> -d

    def _morts(self):
        vivants, file = self.cibles, [b for b in self._bits(self.cibles)]
        while file:
            b = file.pop()
            for d in self.pas:                                # the box came from b-d, pushed by someone at b-2d
                origine, pousseur = self._decaler(b, -d), self._decaler(b, -2*d)
                if origine & self.libre and pousseur & self.libre and not origine & vivants:
                    vivants |= origine
                    file.append(origine)
        return self.libre & ~vivants

    def _distances(self, cible):
        """Pushes a box needs, at least, from every square to this goal."""
        dist = {cible: 0}
        file = deque(dist)
        while file:
            b = file.popleft()
            for d in self.pas:
                origine, pousseur = self._decaler(b, -d), self._decaler(b, -2*d)
                if origine & self.libre and pousseur & self.libre and origine not in dist:
                    dist[origine] = dist[b]+1
                    file.append(origine)
        return dist

    @staticmethod
    def _bits(m):
        while m:
            b = m & -m
            yield b
            m ^= b

    def atteint(self, depuis, caisses):
        ouvert = self.libre & ~caisses
        zone = depuis
        while True:
            suite = (zone | zone << 1 | zone >> 1 | zone << self.L | zone >> self.L) & ouvert
            if suite == zone:
                return zone
            zone = suite

    def _gele(self, b, caisses):
        """A box just pushed to b sits in a 2x2 block of boxes and walls, one of them off its goal."""
        plein = caisses | ~self.libre
        for dv in (self.L, -self.L):
            for dh in (1, -1):
                bloc = b | self._decaler(b, dv) | self._decaler(b, dh) | self._decaler(b, dv+dh)
                if bloc & plein == bloc and bloc & caisses & ~self.cibles:
                    return True
        return False

    def _h(self, caisses):
        """Cheapest way to give every box its own goal (or every goal its own box): a lower bound on the
        pushes left, and 10**6 when no such assignment exists."""
        connu = self._h_vus.get(caisses)
        if connu is not None:
            return connu
        boites = list(self._bits(caisses))
        if len(boites) <= len(self.distances):
            lignes = [[d.get(b) for d in self.distances] for b in boites]
        else:
            lignes = [[d.get(b) for b in boites] for d in self.distances]
        etats = {0: 0}
        for ligne in lignes:
            suite = {}
            for pris, cout in etats.items():
                for j, c in enumerate(ligne):
                    if c is not None and not pris >> j & 1:
                        cle, total = pris | 1 << j, cout+c
                        if total < suite.get(cle, 10**6):
                            suite[cle] = total
            etats = suite
            if not etats:
                break
        h = min(etats.values()) if etats else 10**6
        if len(self._h_vus) < 200000:
            self._h_vus[caisses] = h
        return h

    def _cle(self, caisses, zone):
        z = self.za[(zone & -zone).bit_length()-1]
        for b in self._bits(caisses):
            z ^= self.zc[b.bit_length()-1]
        return z

    def gagne(self, caisses):
        n_c, n_b = bin(self.cibles).count("1"), bin(caisses).count("1")
        return (caisses & self.cibles == caisses) if n_b <= n_c else (self.cibles & caisses == self.cibles)

    def resoudre(self, joueur, caisses, budget_ms=25., noeuds=NOEUDS26B):
        """Pushes [(box (r, c), (dr, dc))] that put every box on a goal, or None within the budget."""
        caisses, depart = self._masque(caisses), self.bit(*joueur)
        if caisses & self.morts or not depart & self.libre:
            return None
        fin = perf_counter()+budget_ms/1000.
        self.noeuds = 0
        seuil = self._h(caisses)
        while seuil < 400:
            vus, chemin = {}, []
            trouve = self._chercher(depart, caisses, 0, seuil, vus, chemin, fin, noeuds)
            if trouve is True:
                return [(self.case(b), self.sens[k]) for b, k in chemin]
            if trouve is None or trouve >= 10**6:
                return None
            seuil = trouve
        return None

    def _chercher(self, joueur, caisses, g, seuil, vus, chemin, fin, noeuds):
        h = self._h(caisses)
        if g+h > seuil:
            return g+h
        if self.gagne(caisses):
            return True
        zone = self.atteint(joueur, caisses)
        cle = self._cle(caisses, zone)
        if vus.get(cle, 10**6) <= g:
            return 10**6
        vus[cle] = g
        self.noeuds += 1
        if self.noeuds >= noeuds or (self.noeuds & 63 == 0 and perf_counter() > fin):
            return None
        mini = 10**6
        ouvert = self.libre & ~caisses & ~self.morts
        coups = []
        for k, d in enumerate(self.pas):
            pousses = caisses & self._decaler(zone, d) & self._decaler(ouvert, -d)
            for b in self._bits(pousses):
                arrivee = self._decaler(b, d)
                suite = caisses ^ b | arrivee
                if not arrivee & self.cibles and self._gele(arrivee, suite):
                    continue
                cout = self._h(suite)
                if cout < 10**6:
                    coups.append((cout, b, k, suite))
        coups.sort(key=lambda x: x[0])
        for _, b, k, suite in coups:
            chemin.append((b, k))
            issue = self._chercher(b, suite, g+1, seuil, vus, chemin, fin, noeuds)
            if issue is True:
                return True
            chemin.pop()
            if issue is None:
                return None
            mini = min(mini, issue)
        return mini

    def marche(self, joueur, caisses, pousses):
        """The pusher's own steps [(dr, dc)] that play `pousses` from where it stands."""
        caisses, pas = set(caisses), []
        for (r, c), (dr, dc) in pousses:
            libres = self._bits_cases(self.libre)-caisses
            chemin = bfs_masque26b(lambda n: [(n[0]+a, n[1]+b) for a, b in VOISINS26B if (n[0]+a, n[1]+b) in libres],
                                   joueur, {(r-dr, c-dc)}) if joueur != (r-dr, c-dc) else [joueur]
            if chemin is None:
                return None
            pas += [(b[0]-a[0], b[1]-a[1]) for a, b in zip(chemin, chemin[1:])]+[(dr, dc)]
            caisses.discard((r, c))
            caisses.add((r+dr, c+dc))
            joueur = (r, c)
        return pas

    def _bits_cases(self, m):
        return {self.case(b) for b in self._bits(m)}


# ---- rooms ----

OUVERT26B, VERROU26B, SENS_UNIQUE26B = "OPEN", "LOCKED_NEEDS_ITEM", "ONE_WAY"


class Salles26b:
    """Room-hash SLAM: which still picture is which room, and what leads from one to another.

    A room is entered in the map only after two still frames in a row (a fade is not a room); its signature
    is a small vector of labels where 0 stands for what moves or was not read, and two signatures are the
    same room when the labels both know agree."""

    def __init__(self, accord=.93):
        self.accord = accord
        self.signatures = []
        self.aretes = {}                                     # (room, exit) -> [room or None, kind]
        self.visites = Counter()
        self.courante = None
        self._calmes, self._attente = 0, None
        self.transitions = 0
        self.coords, self.etages = {}, 0                     # room -> (x, y, level) on the map
        self.rupture, self.par = False, None

    @staticmethod
    def signature(etiquettes, masque=None):
        s = np.asarray(etiquettes, np.int32).ravel().copy()
        if masque is not None:
            s[np.asarray(masque, bool).ravel()] = 0
        return s

    def chercher(self, signature):
        return next((i for i in range(len(self.signatures)) if self._compatible(i, signature, self.accord)), None)

    def voir(self, signature, part_changee, sortie=None, *, fin=False):
        """One frame's verdict. Returns the room index when the frame is a room that is settled, else None.

        Rooms that look alike are told apart by where they are: leaving by an exit that has a direction
        lands one step that way on the map; with no direction (stairs, a new level) the look decides."""
        self.rupture = False
        if part_changee > CALME_SALLE26B:
            self._calmes = 0
            if part_changee > SALLE26B and not fin and self._attente is None:
                self._attente = (self.courante, sortie)      # something big happened: wait for it to settle
            return None
        self._calmes += 1
        if self._attente is None and self.courante is not None:
            vide = self.signatures[self.courante] == 0       # what was hidden is learned as it shows
            if vide.shape == signature.shape:
                self.signatures[self.courante][vide] = signature[vide]
            return self.courante
        if self._calmes < 2:
            return None
        origine, par = self._attente or (None, None)
        self._attente, self.par = None, par
        sens = par[-2:] if isinstance(par, tuple) and len(par) >= 2 and all(
            isinstance(v, (int, np.integer)) for v in par[-2:]) else None
        if origine is not None and sens is not None:
            x, y, z = self.coords[origine]
            but = (x+int(sens[1]), y+int(sens[0]), z)
            i = next((j for j, c in self.coords.items() if c == but and self._compatible(j, signature, .8)), None)
            if i is None:
                i = self._ajouter(signature, but)
        else:
            i = self.chercher(signature)
            if i is None:
                i = self._ajouter(signature, (0, 0, self.etages))
                self.etages += 1
        self.rupture = origine is not None
        if i != origine:
            self.visites[i] += 1
            if origine is not None:
                self.transitions += 1
                if par is not None:
                    self.aretes[(origine, par)] = [i, OUVERT26B]
        self.courante = i
        return i

    def _compatible(self, i, signature, accord):
        connue = self.signatures[i]
        if connue.shape != signature.shape:
            return False
        communs = (connue != 0) & (signature != 0)
        return communs.sum() >= .5*len(signature) and (connue[communs] == signature[communs]).mean() >= accord

    def _ajouter(self, signature, coord):
        self.signatures.append(signature.copy())
        self.coords[len(self.signatures)-1] = coord
        return len(self.signatures)-1

    def verrouiller(self, salle, sortie):
        arete = self.aretes.setdefault((salle, sortie), [None, VERROU26B])
        if arete[0] is None:
            arete[1] = VERROU26B

    def rouvrir(self):
        """A new item was read: what was locked is worth another try."""
        for arete in self.aretes.values():
            if arete[1] == VERROU26B and arete[0] is None:
                arete[1] = OUVERT26B

    def sens_unique(self, salle, sortie):
        if (salle, sortie) in self.aretes:
            self.aretes[(salle, sortie)][1] = SENS_UNIQUE26B

    def frontieres(self, salle, sorties):
        """Exits of a room never taken and not locked, in the order given."""
        return [s for s in sorties if (salle, s) not in self.aretes
                or (self.aretes[(salle, s)][0] is None and self.aretes[(salle, s)][1] == OUVERT26B)]

    def graphe(self):
        return {k: tuple(v) for k, v in self.aretes.items()}


# ---- the tile world and its explorer ----

@dataclass
class Resultat26b:
    genre: str                   # "avance", "bloque", "pousse", "salle", "inconnu"
    de: tuple = None
    vers: tuple = None


class Monde26b:
    """What the tiles of the rooms are, learnt one verified step at a time."""

    def __init__(self, reduction=1):
        self.reduction = max(1, reduction)
        self.tuiles = Tuiles26b(reduction)
        self.croyance = Croyance26b()
        self.foulee = Foulee26b(2./self.reduction)
        self.salles = Salles26b()
        self.trame = self.fft = None
        self.lecture = None
        self.joueur = None                                   # (r, c)
        self.look_joueur = None
        self.suspects = []                                   # [look, {key: Counter of ways it moved}, last tile]
        self.sens = {}                                       # key -> Counter of (dr, dc) it really moved
        self.pousses, self.mobiles = [], []                  # centre colours of what is pushed / moves alone
        self.vus_bouger = []                                 # seen moving alone once: not yet believed
        self.mobiles_t = []                                  # when each look in `mobiles` was believed
        self.impasses = 0                                    # turns in a row with no way but a step aside
        self.blessures, self.force_t = 0, -10.               # lives lost walking into what moves by itself
        self.forces = Counter()                              # room -> forced steps taken there (three at most)
        self.prudent = False                                 # set by the agent when a life is long to rebuild
        self.hors_trame = 0                                  # things seen crossing tiles without landing on them
        self.alignes = self.desalignes = self.derives = 0
        self.reserve = None                                  # lives left beyond the last one, read off the HUD
        self.passages, self.errances = Counter(), 0          # (room, r, c) -> times stepped on; wanders asked
        self.visites, self.verrous = set(), {}               # (room, r, c); (room, r, c) -> inventory version
        self.bords = set()                                   # (room, r, c, dr, dc) exits tried
        self.cibles = {}                                     # room -> {type: set of cells seen with that type}
        self.version = 0                                     # grows whenever something new is carried
        self.ramasses = 0
        self.declencheurs = {}                               # (room, r, c) -> cells that changed elsewhere
        self.sondes = 0
        self.gris = None
        self.compte = Counter()
        self.plan_sokoban, self.echecs_sokoban, self.hypothese = None, 0, None
        self.refus_cibles = set()
        self.budget_sokoban = 25.
        self.dernier_pousse_t = -10.

    # -- reading
    def salle(self):
        return self.salles.courante

    def regarder(self, rgb, gris, boite, t, *, fin=False, libre=False):
        """A still frame: lock the lattice if it can be, read the tiles, settle the room. True when read.

        `libre` says no key was pressed since the previous read: a player that moved all the same is not the
        piece of a tile world (it falls, it slides), and after two such moves it is not treated as one."""
        part = 1. if self.gris is None or self.gris.shape != gris.shape else float(
            (np.abs(gris.astype(np.int16)-self.gris) >= 18).mean())
        self.gris = gris
        if self.trame is None or part > SALLE26B:
            fft = trame_fft26b(gris, boite)
            self.compte["fft_essais"] += 1
            self.compte["fft_trouvees"] += int(fft is not None)
            self.fft = fft or self.fft
            trame = self.foulee.trame(boite, fft or self.fft)
            if trame is not None and (self.trame is None or (trame.lignes, trame.colonnes) != (
                    self.trame.lignes, self.trame.colonnes) or abs(trame.ox-self.trame.ox) > 1.5
                    or abs(trame.oy-self.trame.oy) > 1.5):
                self.trame, self.lecture, self.joueur = trame, None, None
                self.compte["trames"] += 1
        if self.trame is None:
            return False
        lecture = self.tuiles.lire(rgb, self.trame, t)
        change, vu = 0., self._vu
        self._vu = lecture
        if vu is not None and vu.types.shape == lecture.types.shape:
            diff = np.abs(lecture.centres-vu.centres).max(axis=2) > LOOK26B
            change = float(diff.mean())
            seuil = max(4, .06*diff.size)                    # walls that turn into floor, floor into walls: no
            commun = lambda l: np.bincount(l.types.ravel())[l.types] > seuil     # step does that, a new deal does
            structure = int((diff & commun(vu) & commun(lecture) & (vu.types != lecture.types)).sum())
            if structure >= 3 or (structure >= 2 and int(diff.sum()) >= 6):
                change, self._redonne = 1., True
        avant = self.salles.courante
        sortie = self._sortie_tentee
        self._sortie_tentee = None if part <= CALME_SALLE26B else sortie
        connue = self.salles.voir(self._signature(lecture), max(part, change if change > SALLE26B else 0.), sortie,
                                  fin=fin)
        if connue is None:
            return False
        if self.salles.rupture and (self._redonne or self.salles.par is None):
            for memoire in (self.visites, self.bords):       # dealt again, or reached without a door: what was
                for cle in [k for k in memoire if k[0] == connue]:       # remembered of this place is void
                    memoire.discard(cle)
            for memoire in (self.verrous, self.declencheurs, self.cibles):
                for cle in [k for k in memoire if (k[0] if isinstance(k, tuple) else k) == connue]:
                    memoire.pop(cle)
            self.lecture, self.plan_sokoban, self._avant = None, None, None
            self.echecs_sokoban, self.budget_sokoban = 0, 25.
            self.vus_bouger = []                             # things dealt elsewhere did not move by themselves
            self.mobiles = [m for m, quand in zip(self.mobiles, self.mobiles_t) if t-quand > 2.]
            self.mobiles_t = [quand for quand in self.mobiles_t if t-quand > 2.]
            self.refus_cibles = {x for x in self.refus_cibles if x[0] != connue}
            self.compte["redonnes"] += 1
        if self.salles.rupture:
            self._redonne = False
        if connue != avant:
            self.lecture, self.joueur, self.plan_sokoban, self.suspects = None, None, None, []
            self._avant, self.echecs_sokoban, self.budget_sokoban = None, 0, 25.
            self.compte["salles"] += 1
        ancien, neuf = self.lecture, self.joueur
        self.lecture = lecture
        self._retrouver()
        if (libre and ancien is not None and neuf is not None and self.joueur is not None and self.joueur != neuf
                and not self.salles.rupture):
            self.derives += 1
            if self.derives >= 2:
                self.look_joueur, self.joueur, self.hors_trame = None, None, self.hors_trame+10
                self.compte["joueur_revoque"] += 1
        self._noter_cibles()
        return True

    _sortie_tentee = None
    _avant = _vu = _gris_avant = None
    _redonne = False

    def _signature(self, lecture):
        """Labels of the room: the archetypes that fill it; what is rare (things, the player) reads 0."""
        types = lecture.types
        n = np.bincount(types.ravel(), minlength=int(types.max())+1)
        return Salles26b.signature(types+1, n[types] < max(3, .04*types.size))

    def _retrouver(self):
        """The player is where its look is; a respawn or a new room moves it without a step."""
        if self.look_joueur is None or self.lecture is None:
            return
        c = self.lecture.centres
        if self.joueur is not None and self.trame.dedans(*self.joueur) and memes26b(c[self.joueur], self.look_joueur):
            return
        ecarts = np.abs(c-np.asarray(self.look_joueur, np.float32)).max(axis=2)
        r, k = np.unravel_index(int(ecarts.argmin()), ecarts.shape)
        self.joueur = (int(r), int(k)) if ecarts[r, k] <= LOOK26B else None

    def _rare(self, k):
        types = self.lecture.types
        return int((types == k).sum()) <= max(4, .06*types.size)

    def _noter_cibles(self):
        salle, types = self.salle(), self.lecture.types
        memoire = self.cibles.setdefault(salle, {})
        for k in np.unique(types):
            if self._rare(int(k)):
                memoire.setdefault(int(k), set()).update((int(r), int(c)) for r, c in zip(*np.nonzero(types == k)))

    # -- what a step did
    def direction(self, touche):
        votes = self.sens.get(touche)
        return votes.most_common(1)[0][0] if votes else SENS26B.get(touche)

    def touche(self, sens, touches):
        """The key that goes this way: one seen doing it, else the one named for it and not seen doing else."""
        prouvees = [k for k in touches if self.sens.get(k) and self.direction(k) == sens]
        if prouvees:
            return prouvees[0]
        return next((k for k in touches if not self.sens.get(k) and SENS26B.get(k) == sens), None)

    def _mouvements(self, avant, apres):
        """Things that left a tile and showed up on the next one: [(from, to)]."""
        change = np.abs(apres.centres-avant.centres).max(axis=2) > LOOK26B
        cases = list(zip(*np.nonzero(change)))
        nombre = np.bincount(avant.types.ravel())
        plafond = max(4, .06*avant.types.size)               # the floor a thing uncovers next to the floor
        liste = []                                           # another thing left did not move: only things do
        for r, c in cases:
            if nombre[avant.types[r, c]] > plafond:
                continue
            for dr, dc in VOISINS26B:
                v = (r+dr, c+dc)
                if self.trame.dedans(*v) and change[v] and memes26b(apres.centres[v], avant.centres[r, c]) \
                        and not memes26b(avant.centres[v], avant.centres[r, c]):
                    liste.append(((int(r), int(c)), (int(v[0]), int(v[1]))))
        nets = []                                            # a thing that swaps with another: the rarer look moved
        for a, b in liste:
            if (b, a) in liste and nombre[avant.types[a]] >= nombre[avant.types[b]]:
                continue
            nets.append((a, b))
        return nets, float(change.mean())

    def pas(self, touche, t=0.):
        """Judge the key press played between the previous still read and this one."""
        avant, apres = self._avant, self.lecture
        if avant is None or apres is None or avant is apres or avant.types.shape != apres.types.shape:
            return Resultat26b("inconnu")
        mouvements, part = self._mouvements(avant, apres)
        if part > SALLE26B:
            return Resultat26b("salle")
        salle = self.salle()
        voulu = self.direction(touche)
        if self.joueur is None or self.look_joueur is None:
            if not self._identifier(touche, mouvements, avant):
                return Resultat26b("inconnu")
            voulu = self.direction(touche)
        depart = self._depart or self.joueur
        mien = next(((a, b) for a, b in mouvements if a == depart), None)
        # what moved without being the player or its push: seen twice, it moves by itself, even if one step
        # had seemed to push it. Nothing is learnt of a step the player cannot be found after: what it pushed
        # would pass for a thing that moves alone
        compte = mien is not None or (self.look_joueur is not None and self.trame.dedans(*depart)
                                      and memes26b(apres.centres[depart], self.look_joueur))
        for a, b in mouvements if compte else ():
            if mien is None or (a != mien[0] and a != mien[1]):
                look = avant.centres[a]
                if any(memes26b(look, x) for x in self.vus_bouger):
                    if not any(memes26b(look, x) for x in self.mobiles) and not (
                            self.look_joueur is not None and memes26b(look, self.look_joueur)):
                        self.mobiles.append(np.asarray(look, np.float32))
                        self.mobiles_t.append(t)
                        if any(memes26b(look, x) for x in self.pousses):
                            self.pousses = [m for m in self.pousses if not memes26b(m, look)]
                            self.plan_sokoban = None
                            self.compte["pousses_revoquees"] += 1
                else:
                    self.vus_bouger.append(np.asarray(look, np.float32))
        if mien is None:
            if voulu is not None:
                cible = (depart[0]+voulu[0], depart[1]+voulu[1])
                if self.trame.dedans(*cible):
                    self.croyance.noter(("passe", int(avant.types[cible])), False)
                    self.verrous[(salle, *cible, *voulu)] = self.version
                else:
                    self.bords.add((salle, *depart, *voulu))
                    self.croyance.noter(("bord", int(avant.types[depart]), voulu), False)
            self.compte["pas_bloques"] += 1
            return Resultat26b("bloque", depart)
        a, b = mien
        sens = (b[0]-a[0], b[1]-a[1])
        if self.alignes+self.desalignes < 12:                # the first steps of a player named on two moves
            juste = self._aligne(a, b)
            self.alignes, self.desalignes = self.alignes+int(juste), self.desalignes+int(not juste)
            if self.desalignes >= 3 and self.desalignes > self.alignes:
                self.look_joueur, self.joueur, self.hors_trame = None, None, self.hors_trame+10
                self.compte["joueur_revoque"] += 1          # it slides: this is not a tile world
                return Resultat26b("inconnu")
        self.sens.setdefault(touche, Counter())[sens] += 1
        self.joueur = b
        self.visites.add((salle, *b))
        self.passages[(salle, *b)] += 1
        self.croyance.noter(("passe", int(apres.types[a])), True)
        self.croyance.noter(("passe", int(avant.types[b])), True)
        self.foulee.noter(sens[1]*self.trame.tw, sens[0]*self.trame.th, *self.trame.centre(*b))
        devant = (b[0]+sens[0], b[1]+sens[1])
        self.compte["pas_avances"] += 1
        if (b, devant) in mouvements and not any(memes26b(avant.centres[b], x) for x in self.mobiles):
            self._apprendre_look(self.pousses, avant.centres[b])     # (what moves alone and stepped away ahead
            self.vus_bouger = [m for m in self.vus_bouger if not memes26b(m, avant.centres[b])]    # was not pushed)
            self.dernier_pousse_t = t
            self.compte["pousses"] += 1
            return Resultat26b("pousse", a, b)
        if not memes26b(avant.centres[b], apres.centres[a]) and self._rare(int(avant.types[b])):
            self.ramasses += 1                               # a thing stood there and is gone: it is carried
            self.version += 1
            self.salles.rouvrir()
            self.compte["ramasses"] += 1
        autres = [(int(r), int(c)) for r, c in zip(*np.nonzero(
            np.abs(apres.centres-avant.centres).max(axis=2) > LOOK26B))
            if (r, c) not in (a, b) and abs(r-b[0])+abs(c-b[1]) > 1 and not any((r, c) in m for m in mouvements)]
        if autres and len(autres) <= 4:                      # stepping here changed tiles elsewhere: a trigger
            self.declencheurs[(salle, *b)] = autres
            self.version += 1
            self.compte["declencheurs"] += 1
        return Resultat26b("avance", a, b)

    _depart = None

    def _apprendre_look(self, liste, look):
        if self.look_joueur is not None and memes26b(look, self.look_joueur):
            return
        if not any(memes26b(look, x) for x in liste):
            liste.append(np.asarray(look, np.float32))

    def _aligne(self, a, b):
        """The thing that left tile a sits in tile b exactly as it sat in a: it jumped one tile, it did not
        slide. A player that glides under its keys crosses tiles too, but never lands on the lattice."""
        if self._gris_avant is None or self.gris is None or self._gris_avant.shape != self.gris.shape:
            return True
        t = self.trame
        l, h = int(t.tw)-2, int(t.th)-2
        if l < 4 or h < 4:
            return True
        xa, ya = int(round(t.ox+a[1]*t.tw))+1, int(round(t.oy+a[0]*t.th))+1
        xb, yb = int(round(t.ox+b[1]*t.tw))+1, int(round(t.oy+b[0]*t.th))+1
        parti = self._gris_avant[ya:ya+h, xa:xa+l].astype(np.int16)
        ecart = 255.
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                arrive = self.gris[max(0, yb+dy):yb+dy+h, max(0, xb+dx):xb+dx+l]
                if arrive.shape == parti.shape and parti.size:
                    ecart = min(ecart, float(np.abs(arrive-parti).mean()))
        return ecart <= 10.

    def _identifier(self, touche, mouvements, avant):
        """Who is the player: the one look that two different keys move two different ways.

        A patroller moves whatever is pressed, and may move the way of the key once by chance: a look is the
        player when two keys each moved it their own named way, or, for keys that do something else than
        their name says, when two keys each moved it the same way twice."""
        self.sondes += 1
        for a, b in mouvements:
            if not self._aligne(a, b):
                self.hors_trame += 1                         # it crossed a tile without landing on the lattice
                continue
            look = avant.centres[a]
            fiche = next((f for f in self.suspects if memes26b(f[0], look)), None)
            if fiche is None:
                fiche = [np.asarray(look, np.float32), {}, b]
                self.suspects.append(fiche)
            fiche[1].setdefault(touche, Counter())[(b[0]-a[0], b[1]-a[1])] += 1
            fiche[2] = b
        for look, votes, place in self.suspects:
            nets = {k: v.most_common(1)[0] for k, v in votes.items()
                    if len(v) == 1 or v.most_common(2)[0][1] > v.most_common(2)[1][1]}
            nommees = [k for k, (s, _) in nets.items() if s == SENS26B.get(k)]
            repetees = [k for k, (_, n) in nets.items() if n >= 2]
            for groupe in (nommees, repetees):
                if len({nets[k][0] for k in groupe}) >= 2:
                    self.look_joueur, self.joueur, self.suspects = look, place, []
                    for k in groupe:
                        self.sens.setdefault(k, Counter())[nets[k][0]] += nets[k][1]
                    garde = [i for i, m in enumerate(self.mobiles) if not memes26b(m, look)]
                    self.mobiles, self.mobiles_t = [self.mobiles[i] for i in garde], [self.mobiles_t[i] for i in garde]
                    self.vus_bouger = [m for m in self.vus_bouger if not memes26b(m, look)]
                    self.pousses = [m for m in self.pousses if not memes26b(m, look)]
                    self._retrouver()
                    mien = next(((a, b) for a, b in mouvements if memes26b(avant.centres[a], look)), None)
                    self._depart = mien[0] if mien else self.joueur      # the step that named it is judged too
                    if self._depart is not None:
                        self.visites.add((self.salle(), *self._depart))
                    self.compte["joueur_identifie"] += 1
                    return True
        return False

    def blesser(self, t):
        """A life was lost (read off the HUD) right after a forced step: that way costs."""
        if t-self.force_t <= 4.:
            self.blessures += 1

    def porter(self):
        """Something new is carried or a counter moved (read off the HUD): locked things deserve a new try."""
        self.version += 1
        self.salles.rouvrir()

    # -- where things are
    def _cases(self, looks):
        """Tiles that show one of these looks. A look that fills the room is the floor or the walls, not a
        thing that is pushed or that moves by itself, whatever one step seemed to show: it is forgotten."""
        if not looks or self.lecture is None:
            return set()
        c = self.lecture.centres
        masque = np.zeros(c.shape[:2], bool)
        plafond = max(8, .12*masque.size)
        for look in list(looks):
            ici = np.abs(c-look).max(axis=2) <= LOOK26B
            if ici.sum() > plafond:
                self._oublier(look)
                continue
            masque |= ici
        return {(int(r), int(k)) for r, k in zip(*np.nonzero(masque))} - ({self.joueur} if self.joueur else set())

    def _oublier(self, look):
        garde = [i for i, m in enumerate(self.mobiles) if m is not look]
        self.mobiles, self.mobiles_t = [self.mobiles[i] for i in garde], [self.mobiles_t[i] for i in garde]
        self.pousses = [m for m in self.pousses if m is not look]
        self.compte["looks_oublies"] += 1

    def caisses(self):
        return self._cases(self.pousses)

    def dangers(self):
        return self._cases(self.mobiles)

    def passable(self, case):
        """True, False, or None when nothing was ever tried on this look."""
        if case == self.joueur:
            return True
        k = int(self.lecture.types[case])
        cle = ("passe", k)
        s, n = self.croyance.comptes.get(cle, (0, 0))
        if not n or (not s and self._rare(k)):               # a rare thing that refused one way may give another
            return None                                      # way (a box against a wall, a door from its back)
        return self.croyance.p(cle) >= .5

    # -- plans
    def _voisins_surs(self, dangers, caisses, marge=2):
        """Tiles a walk may use. What moves by itself moves after the player: two tiles away it cannot even
        come next to the player (marge 2), one tile away it cannot touch it (1); 0 only spares its own tile,
        None not even that."""
        interdits = set(caisses) | (set(dangers) if marge is not None else set())
        for r, c in dangers if marge else ():
            interdits.update((r+a, c+b) for a in range(-marge, marge+1) for b in range(-marge, marge+1)
                             if abs(a)+abs(b) <= marge)
        interdits.discard(self.joueur)

        def voisins(n):
            for dr, dc in VOISINS26B:
                v = (n[0]+dr, n[1]+dc)
                if self.trame.dedans(*v) and v not in interdits and self.passable(v):
                    yield v
        return voisins, interdits

    def _plan_exploration(self, touches, marge=2, choses=False):
        """The nearest thing worth a step: an untried look, a thing never stepped on, an exit never taken.

        Tiles next to what moves by itself are left alone; when that leaves no way at all (a patroller that
        only moves after the player stands in the corridor), they are walked, one step at a time."""
        salle, joueur = self.salle(), self.joueur
        caisses, dangers = self.caisses(), self.dangers()
        voisins, interdits = self._voisins_surs(dangers, caisses, marge)
        distance, parents, file = {joueur: 0}, {joueur: None}, deque([joueur])
        meilleur = None
        types = self.lecture.types.tolist()                  # read once: a re-plan stays under a millisecond
        nombre = np.bincount(self.lecture.types.ravel())
        rares = (nombre <= max(4, .06*self.lecture.types.size)).tolist()
        etats = {}

        def passable(v):
            k = types[v[0]][v[1]]
            if k not in etats:
                s, n = self.croyance.comptes.get(("passe", k), (0, 0))
                etats[k] = None if not n or (not s and rares[k]) else (s+1.)/(n+2.) >= .5
            return etats[k]
        while file:
            n = file.popleft()
            for dr, dc in VOISINS26B:
                v = (n[0]+dr, n[1]+dc)
                if not self.trame.dedans(*v):
                    k = types[n[0]][n[1]]
                    if (salle, *n, dr, dc) not in self.bords and self.croyance.p(("bord", k, (dr, dc))) >= .5 \
                            and self.salles.aretes.get((salle, (*n, dr, dc)), [None, OUVERT26B])[1] != VERROU26B:
                        cout = distance[n]+1+3
                        if meilleur is None or cout < meilleur[0]:
                            meilleur = (cout, n, (dr, dc))
                    continue
                if v in interdits or v in distance or self.verrous.get((salle, *v, dr, dc)) == self.version:
                    continue
                if v in dangers:                             # never a goal; a way through only when forced
                    distance[v], parents[v] = distance[n]+1, n
                    file.append(v)
                    continue
                etat = passable(v)
                if etat is False:
                    continue
                k = types[v[0]][v[1]]
                nouveau = etat is None or (rares[k] and (salle, *v) not in self.visites)
                if nouveau and (rares[k] or not choses):
                    cout = distance[n]+1+(0 if rares[k] else 6)
                    if meilleur is None or cout < meilleur[0]:
                        meilleur = (cout, n, (dr, dc))
                if etat:
                    distance[v], parents[v] = distance[n]+1, n
                    file.append(v)
        if meilleur is not None and marge == 2:
            self.impasses = 0
        if meilleur is None:
            if marge == 2 and dangers:
                self.compte["plans_risques"] += 1
                risque = (self._plan_exploration(touches, 1, True) or [])[:1]    # only for a thing worth it
                if risque:
                    return risque
                self.impasses += 1
                # it will not leave the only way to a thing never reached: go, and see what touching it does.
                # With a life counter read, a touch is affordable while a life is left beyond the last one,
                # and two of them when two things that move by themselves are near (both may touch on one
                # step); with none read, three forced steps per room at most, none after one that cost a life
                proches = sum(1 for r, c in dangers if abs(r-joueur[0])+abs(c-joueur[1]) <= 3)
                permis = self.reserve >= min(2, max(1, proches)) if self.reserve is not None else (
                    not self.blessures and self.forces[salle] < 3)
                if self.impasses > (3 if self.reserve else 6) and not self.prudent and permis:
                    force = (self._plan_exploration(touches, 0, True)
                             or self._plan_exploration(touches, None, True) or [])[:1]
                    if force:
                        self.forces[salle] += 1
                        self.compte["pas_forces"] += 1
                        self.force_t = self.lecture.t
                        return force
                # what moves only after the player stands in the only way: a step aside lets it move on
                loin = lambda v: min(abs(v[0]-r)+abs(v[1]-c) for r, c in dangers)
                cotes = [(loin((joueur[0]+dr, joueur[1]+dc)), (dr, dc)) for dr, dc in VOISINS26B
                         if self.trame.dedans(joueur[0]+dr, joueur[1]+dc)
                         and (joueur[0]+dr, joueur[1]+dc) not in dangers and (joueur[0]+dr, joueur[1]+dc) not in caisses
                         and self.passable((joueur[0]+dr, joueur[1]+dc))]
                # a dozen turns given away (forty on the last life, where no touch is affordable): beyond
                # that the walk has no answer and says so
                if cotes and self.impasses <= (40 if self.reserve == 0 else 12):
                    self.compte["pas_de_cote"] += 1
                    return [max(cotes)[1]]
            return None
        _, n, dernier = meilleur
        chemin = []
        while parents[n] is not None:
            p = parents[n]
            chemin.append((n[0]-p[0], n[1]-p[1]))
            n = p
        return chemin[::-1]+[dernier]

    def _plan_sokoban(self):
        """Boxes to goals. Goals are a guess until it pays: the rare looks boxes can rest on."""
        salle, caisses = self.salle(), self.caisses()
        memoire = self.cibles.get(salle, {})
        libres = {(r, c) for r in range(self.trame.lignes) for c in range(self.trame.colonnes)
                  if (r, c) in caisses or self.passable((r, c))}
        candidats = []
        for k, cases in memoire.items():
            if (salle, k) in self.refus_cibles or (self.croyance.essais(("passe", k))
                                                   and self.croyance.p(("passe", k)) < .5):
                continue
            look = self.tuiles.centroides[k][3:]
            if any(memes26b(look, x) for x in self.pousses+self.mobiles) or (
                    self.look_joueur is not None and memes26b(look, self.look_joueur)):
                continue
            visibles = {c for c in cases if c in libres or self.lecture.types[c] == k}
            if visibles and len(visibles) <= max(len(caisses), 1)+2:
                preuve = self.croyance.p(("cible", k))
                candidats.append((-preuve, abs(len(visibles)-len(caisses)), k, visibles))
        for _, _, k, cibles in sorted(candidats, key=lambda x: x[:3]):
            solveur = Sokoban26b(libres | cibles, cibles, self.trame.lignes, self.trame.colonnes)
            debut = perf_counter()
            pousses = solveur.resoudre(self.joueur, caisses, self.budget_sokoban)
            self.compte["sokoban_ms"] = round((perf_counter()-debut)*1000, 2)
            self.compte["sokoban_noeuds"] = solveur.noeuds
            if pousses:
                pas = solveur.marche(self.joueur, caisses, pousses)
                if pas:
                    self.hypothese = k
                    self.compte["sokoban_resolus"] += 1
                    return pas
            elif pousses == [] and caisses:                  # every box already rests on this look: not the goals
                self.refus_cibles.add((salle, k))
        self.echecs_sokoban += 1
        self.budget_sokoban = min(100., self.budget_sokoban*2)
        return None

    def gain(self, t):
        """The score went up (read off the HUD): if a box was just pushed, its goals are the right guess."""
        if self.hypothese is not None and t-self.dernier_pousse_t <= 3.:
            self.croyance.noter(("cible", self.hypothese), True)

    def proposer(self, touches):
        """Keys of the next verified steps (at most five; one when something that moves alone is near)."""
        if self.lecture is None or self.trame is None:
            return []
        if self.joueur is None or self.look_joueur is None:
            if self.sondes >= 12:
                return []
            parmi = {}
            for k in touches:                                # one key per way, the first named for it
                if SENS26B.get(k):
                    parmi.setdefault(SENS26B[k], k)
            ordre = [parmi[s] for s in VOISINS26B if s in parmi]         # right, down, left, up: axes alternate
            return [ordre[self.sondes % len(ordre)]] if ordre else []
        chemin, caisses = None, self.caisses()
        if self.pousses and caisses:                         # boxes are pushed on an exact plan or not at all:
            etat = (self.joueur, frozenset(caisses))         # a wrong push cannot be undone
            if self.plan_sokoban is not None and self.plan_sokoban[0] == etat:
                chemin = self.plan_sokoban[1]
            elif self.echecs_sokoban < 6:
                chemin = self._plan_sokoban()
            self.plan_sokoban = None
            if not chemin:
                self.compte["sokoban_sans_plan"] += 1
        sokoban = bool(chemin)
        if not chemin:
            chemin = self._plan_exploration(touches)
        if not chemin:
            return []
        dangers = self.dangers()
        pres = any(abs(r-self.joueur[0])+abs(c-self.joueur[1]) <= PRUDENCE26B for r, c in dangers)
        troncon = chemin[:1 if pres else TRONCON26B]
        touches_plan = [self.touche(s, touches) for s in troncon]
        if None in touches_plan:
            touches_plan = touches_plan[:touches_plan.index(None)]
            troncon = troncon[:len(touches_plan)]
        if sokoban and len(chemin) > len(troncon):           # the rest of the plan holds if the world obeys
            joueur, boites = self.joueur, set(caisses)
            for dr, dc in troncon:
                joueur = (joueur[0]+dr, joueur[1]+dc)
                if joueur in boites:
                    boites.discard(joueur)
                    boites.add((joueur[0]+dr, joueur[1]+dc))
            self.plan_sokoban = ((joueur, frozenset(boites)), chemin[len(troncon):])
        self.compte["troncons"] += 1
        self.compte["troncons_prudents"] += int(pres)
        self.compte["pas_planifies"] += len(touches_plan)
        return touches_plan

    def errer(self, touches):
        """Nothing left worth a step and nobody has a better idea: what refused the player here is tried
        again one time in three (a door may open once something else was done), else the walk goes to the
        reachable tile least stepped on, so that the room is seen again from elsewhere. Keys of one short
        stretch, or [] when the player cannot move at all."""
        if self.lecture is None or self.trame is None or self.joueur is None or self.look_joueur is None:
            return []
        salle = self.salle()
        if self.errances % 3 == 0:
            for cle in [k for k, v in self.verrous.items() if k[0] == salle and v == self.version]:
                self.verrous.pop(cle)
        self.errances += 1
        chemin = self._plan_exploration(touches)
        if not chemin:
            voisins, _ = self._voisins_surs(self.dangers(), self.caisses(), 1)
            distance, parents, file = {self.joueur: 0}, {self.joueur: None}, deque([self.joueur])
            while file:
                n = file.popleft()
                for v in voisins(n):
                    if v not in distance:
                        distance[v], parents[v] = distance[n]+1, n
                        file.append(v)
            buts = [v for v in distance if v != self.joueur]
            if not buts:
                return []
            n = min(buts, key=lambda v: (self.passages[(salle, *v)], -distance[v], v))
            chemin = []
            while parents[n] is not None:
                p = parents[n]
                chemin.append((n[0]-p[0], n[1]-p[1]))
                n = p
            chemin = chemin[::-1]
        plan = [self.touche(s, touches) for s in chemin[:TRONCON26B]]
        if None in plan:
            plan = plan[:plan.index(None)]
        self.compte["errances"] += int(bool(plan))
        return plan

    def vu_avancer(self, touche):
        """The read just made already shows the step in flight done: the player sits one tile further the
        way of the key, as it sat where it left, and nothing that moves by itself is near. Judging the step
        on this frame is then the same as judging it two still frames later."""
        avant, apres, sens = self._avant, self.lecture, self.direction(touche)
        depart = self._depart or self.joueur
        if (avant is None or apres is None or avant is apres or sens is None or depart is None
                or self.look_joueur is None or avant.types.shape != apres.types.shape):
            return False
        arrivee = (depart[0]+sens[0], depart[1]+sens[1])
        if not self.trame.dedans(*arrivee) or not memes26b(apres.centres[arrivee], self.look_joueur):
            return False
        if any(abs(r-arrivee[0])+abs(c-arrivee[1]) <= PRUDENCE26B+2 for r, c in self.dangers()):
            return False
        mouvements, part = self._mouvements(avant, apres)
        return part <= SALLE26B and (depart, arrivee) in mouvements and self._aligne(depart, arrivee)

    def attendre(self, touche):
        """A key is about to be played from here: remember from where, and which exit it may take."""
        self._depart, self._avant, self._gris_avant = self.joueur, self.lecture, self.gris
        sens = self.direction(touche)
        if self.joueur is not None and sens is not None:
            v = (self.joueur[0]+sens[0], self.joueur[1]+sens[1])
            self._sortie_tentee = (*self.joueur, *sens) if not self.trame.dedans(*v) else None

    def faits(self):
        """Lines for the model: only what was counted."""
        if self.trame is None or self.lecture is None:
            return []
        t = self.trame
        lignes = [f"TILES: {t.colonnes}x{t.lignes} lattice, one key press moves one tile"]
        if self.joueur is not None:
            lignes.append(f"YOU on tile column {self.joueur[1]+1}, row {self.joueur[0]+1}")
        caisses = self.caisses()
        if caisses:
            lignes.append("PUSHABLE at "+", ".join(f"c{c+1} r{r+1}" for r, c in sorted(caisses)[:6]))
            if self.echecs_sokoban:
                lignes.append("No way found to push them all home from here: a restart key, if any, resets them")
        if self.dangers():
            lignes.append("MOVES BY ITSELF at "+", ".join(f"c{c+1} r{r+1}" for r, c in sorted(self.dangers())[:6]))
        if self.salles.transitions:
            lignes.append(f"ROOMS seen: {len(self.salles.signatures)}, now in room {self.salle()+1}")
        return lignes
