"""Phase 26 control: which object the keys move, how, and five servo verbs played at the frame rate.

The causal matrix W is measured from the agent's own inputs and the tracks of vision26: it names the player,
proves an inverted or swapped axis, and lets a verb steer whatever the mapping is. A verb is compiled into a
micro-sequence of five 50 ms sub-steps for the next 250 ms, replanned at every decision, so the game never
waits for the model. Nothing here knows a game.
"""
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from agent.phase21 import Op21, lire21, touche21
from agent.vision26 import AGE_STABLE26, COLS26, ROWS26, SIM_DT26


IMAGES26 = 20                    # frames per second
PAS26 = 5                        # sub-steps of a micro-sequence: 5 x 50 ms cover the 200 ms to the next decision
EFFET26 = 4                      # frames between an observation and the grid point its reply takes effect at
AXES26 = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1),
          "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1)}
TOUCHES26 = tuple(AXES26)
OPPOSEES26 = {"ArrowLeft": "ArrowRight", "ArrowRight": "ArrowLeft", "ArrowUp": "ArrowDown",
              "ArrowDown": "ArrowUp", "a": "d", "d": "a", "w": "s", "s": "w"}
GROUPES26 = ((frozenset({"ArrowLeft", "a"}), frozenset({"ArrowRight", "d"})),
             (frozenset({"ArrowUp", "w"}), frozenset({"ArrowDown", "s"})))
NOMS_SENS26 = {(-1, 0): "LEFT", (1, 0): "RIGHT", (0, -1): "UP", (0, 1): "DOWN"}
MUR26 = 1.5                      # native pixels under which a pushed player did not move: a wall
R2_AVATAR26 = .75                # share of a track's motion the keys must explain to be the player
R2_INVERSION26 = .85             # and to prove that an axis is inverted or swapped
INFORMATIFS26 = 8                # pushed samples needed before a track is judged
TRANSITIONS26 = 2                # changes of the held keys the samples must span: a start and a stop
CONTRASTE26 = .6                 # analysis pixels per frame two key states must differ by
NET26 = .7                       # share of a track's samples the keys must predict for it to be the player
DOUTE26 = 30                     # samples a track named by its look alone may stay deaf to the player's keys
REFUS_S26 = 5.                   # seconds such a track is then set aside: a player held by a wall comes back
AVANCE_MAX26 = .65               # seconds of lead an aimed shot may take
PERDU_VERBE26 = 2                # frames a target may be lost before its verb is cancelled
PAUSE_AVOID26 = .15              # seconds an escape direction is kept before it may change


# ---- what the keys were, frame by frame ----

def pas_action26(action):
    """The key and button states an action plays, as [(keys, buttons, frames)], or None when it changes
    nothing (skip, scroll)."""
    outil, p = action.tool, action.params
    if outil == "sequence":
        pas = []
        for s in p.get("steps", ()):
            frames = s.get("duration_frames")
            if frames is None:
                frames = round(s.get("duration_ms", 0)*IMAGES26/1000)
            pas.append((frozenset(s.get("keys", ())), frozenset(s.get("buttons", ())), int(frames)))
        return pas
    if outil == "press_key":
        return [(frozenset({p["key"]}), frozenset(), max(1, round(p.get("hold_ms", 100)*IMAGES26/1000))),
                (frozenset(), frozenset(), 0)]
    if outil == "hold_keys":
        return [(frozenset(p["keys"]), frozenset(), max(1, round(p["duration_ms"]*IMAGES26/1000))),
                (frozenset(), frozenset(), 0)]
    if outil in ("click", "drag"):
        return [(frozenset(), frozenset({p.get("button", "left")}), 2), (frozenset(), frozenset(), 0)]
    if outil in ("move", "wait"):
        return [(frozenset(), frozenset(), 0)]
    return None


class Chronologie26:
    """Keys held at each frame, rebuilt from the agent's own programs and the frame each took effect at."""

    def __init__(self):
        self.etats = {}                      # frame -> frozenset of keys
        self.attente = None
        self.queue = (frozenset(), 0)        # state kept after the last program, from its end frame
        self.effets = deque(maxlen=8)        # (frame a direction key went down, key)

    def envoyer(self, action):
        self.attente = pas_action26(action)

    def confirmer(self, retour, frame):
        """Call with every observation: `retour` is obs.last_action, `frame` the observation's frame."""
        pas, self.attente = self.attente, None
        if pas is None or not retour.get("ok", True):
            return
        debut = retour.get("frame")
        debut = int(debut) if isinstance(debut, (int, float)) else int(frame)
        for f in [f for f in self.etats if f >= debut]:
            del self.etats[f]
        avant = self.etat(debut-1)
        f = debut
        dernier = frozenset()
        for touches, _, frames in pas:
            for k in range(frames):
                self.etats[f+k] = touches
            f += frames
            dernier = touches
        self.queue = (dernier, f)
        premier = pas[0][0] if pas else frozenset()
        for touche in premier-avant:
            if touche in AXES26:
                self.effets.append((debut, touche))
        for vieux in [x for x in self.etats if x < debut-240]:
            del self.etats[vieux]

    def etat(self, frame):
        if frame in self.etats:
            return self.etats[frame]
        touches, fin = self.queue
        return touches if fin <= frame < fin+200 else frozenset()

    def usage(self, f0, f1, retard=0):
        """Frames each direction key was held over [f0, f1), `retard` frames earlier."""
        compte = {}
        for f in range(f0-retard, f1-retard):
            for touche in self.etat(f):
                if touche in AXES26:
                    compte[touche] = compte.get(touche, 0)+1
        return compte


# ---- the causal matrix ----

def huber26(X, y, iterations=4):
    """Robust least squares y ~ X w without intercept; returns (w, weights)."""
    poids = np.ones(len(y))
    w = np.zeros(X.shape[1])
    for _ in range(iterations):
        racine = np.sqrt(poids)[:, None]
        w, *_ = np.linalg.lstsq(X*racine, y*racine[:, 0], rcond=None)
        residus = np.abs(y-X @ w)
        echelle = 1.4826*float(np.median(residus))+.15
        poids = np.where(residus <= 1.5*echelle, 1., 1.5*echelle/np.maximum(residus, 1e-9))
    return w, poids


@dataclass
class Jugement26:
    piste: int
    r2: float
    W: dict                      # key -> (dx, dy) analysis pixels per frame held
    n: dict                      # key -> pushed samples
    consensus: dict = field(default_factory=dict)   # key -> direction agreed by its pushes alone, no camera
    directs: dict = field(default_factory=dict)     # key -> median displacement per frame when held alone
    transitions: int = 0                            # changes of the held keys the samples span
    net: float = 0.                                 # share of the samples the fit predicts within a third


class Causal26:
    """W: analysis pixels of displacement per frame each key is held, estimated per track.

    A sample is one interval between two processed frames: how long each key was held (shifted by the motor
    delay) and how far the track moved, camera removed. Pushed samples that did not move (a wall) and unpushed
    samples that moved (glide, gravity, an object of its own) do not enter the fit. The player is the track
    whose motion the keys explain; an axis is declared inverted or swapped only on repeated proof."""

    def __init__(self, reduction, chrono):
        self.reduction, self.chrono = reduction, chrono
        self.seuil = max(.6, MUR26/reduction)
        self.echantillons = {}               # track id -> deque of (f0, f1, dx, dy, camera)
        self.avant = {}                      # track id -> (x, y)
        self.jugement = None
        self.avatar = None
        self.W = {}                          # the player's matrix, kept across lives
        self.n = {}
        self.preuves = {}                    # key -> measured direction, proven without camera
        self._candidats = {}                 # key -> (direction read, judgments in a row)
        self.bloque = 0                      # pushed samples in a row without a move
        self.douteux, self.sourd = False, 0  # named by its look alone; samples its keys did not move it
        self.refuses = {}                    # look-alike the keys did not move -> time it may be tried again
        self.retard, self.retard_p, self.retard_n = 1., 4., 0     # motor delay (frames), its variance
        self.rotation = False
        self.apparence = None                # (rgb, area, place) of the player, to find it again
        self.vu_t = 0.                       # game time the player was last seen

    def purger(self):
        """A reload, a new screen: positions are void, what was learned about the keys stays."""
        self.echantillons, self.avant = {}, {}
        self.avatar, self.jugement, self.bloque = None, None, 0
        self.douteux, self.sourd, self.refuses = False, 0, {}
        if self.apparence is not None:
            self.apparence = (*self.apparence[:2], None)

    @property
    def delai(self):
        return max(0, min(3, int(round(self.retard))))

    def observer(self, pistes, f0, f1, camera):
        """One interval between the frames f0 and f1; `camera` is the shift measured over it (or None)."""
        cx, cy = camera or (0., 0.)
        vivants = set()
        for p in pistes:
            vivants.add(p.id)
            if p.perdu or p.texte or p.decor:
                self.avant.pop(p.id, None)
                continue
            avant = self.avant.get(p.id)
            self.avant[p.id] = (p.mx, p.my)                 # measured centres: a filter would smear the cause
            if avant is None:
                continue
            self.echantillons.setdefault(p.id, deque(maxlen=96)).append(
                (f0, f1, p.mx-avant[0]-cx, p.my-avant[1]-cy, camera is not None))
        for ident in [i for i in self.echantillons if i not in vivants]:
            del self.echantillons[ident]
            self.avant.pop(ident, None)
        derniers = self.echantillons.get(self.avatar) if self.avatar is not None else None
        if derniers and derniers[-1][1] == f1:
            _, _, dx, dy, _ = derniers[-1]
            usage = self.chrono.usage(f0, f1, self.delai)
            if usage:
                self.bloque = self.bloque+1 if math.hypot(dx, dy) < self.seuil else 0
            if self.douteux:                                # known by its look alone: do the keys move it?
                ax = sum(self.W[k][0]*n for k, n in usage.items() if k in self.W)
                ay = sum(self.W[k][1]*n for k, n in usage.items() if k in self.W)
                if math.hypot(ax, ay) >= self.seuil:        # keys known to move the player are held
                    if math.hypot(dx, dy) < self.seuil:
                        self.sourd += 1
                    elif dx*ax+dy*ay > 0:
                        self.douteux, self.sourd = False, 0

    def _juger(self, ident, retard):
        lignes = self.echantillons.get(ident, ())
        usages = [self.chrono.usage(f0, f1, retard) for f0, f1, *_ in lignes]
        touches = sorted({k for u in usages for k in u})
        if not touches:
            return None
        X, Y, cam, pousse = [], [], [], []
        repos, glisse, seules, pures = 0, [0, 0], {}, {}
        for u, (f0, f1, dx, dy, camera) in zip(usages, lignes):
            seuil = max(self.seuil, .25*(f1-f0))            # a quarter of a pixel per frame is not a move
            bouge = math.hypot(dx, dy) >= seuil
            if len(u) == 1 and bouge and not camera:        # one key alone, no camera: the cleanest evidence
                touche, tenue = next(iter(u.items()))
                seules.setdefault(touche, []).append(sens26((dx, dy)))
                if tenue == f1-f0:                          # held over the whole interval
                    pures.setdefault(touche, []).append((dx/tenue, dy/tenue))
            if not u:
                repos += 1
                glisse[0] += abs(dx) >= seuil
                glisse[1] += abs(dy) >= seuil
            if (u and not bouge) or (not u and bouge):
                continue                                    # a wall; or glide, gravity, an object of its own
            X.append([u.get(k, 0) for k in touches])
            Y.append((dx, dy))
            cam.append(camera)
            pousse.append(bool(u))
        n_pousses = sum(pousse)
        if n_pousses < INFORMATIFS26:
            return None
        X, Y = np.array(X, float), np.array(Y, float)
        etats = [tuple(bool(v) for v in ligne) for ligne in X]
        transitions = sum(a != b for a, b in zip(etats, etats[1:]))
        if transitions < TRANSITIONS26:
            return None                                     # the keys must change for a cause to show
        colonnes, r2 = [], []
        for axe in (0, 1):
            w, poids = huber26(X, Y[:, axe])
            total = float((poids*(Y[:, axe]-np.average(Y[:, axe], weights=poids))**2).sum())
            reste = float((poids*(Y[:, axe]-X @ w)**2).sum())
            assez = float(np.abs(Y[:, axe]).sum()) >= self.seuil*n_pousses*.5
            # an axis along which the track moves by itself (gravity, inertia, a drift) proves nothing
            autonome = glisse[axe] >= 3 and glisse[axe] >= .25*repos
            # a share of variance means nothing when there is no variance: a steady drift is not explained
            varie = total/max(float(poids.sum()), 1e-9) >= .25
            r2.append(1.-reste/total if assez and varie and not autonome else 0.)
            colonnes.append(w if r2[-1] >= .5 else np.zeros(len(touches)))   # an axis the keys do not explain
        W = {k: (float(colonnes[0][i]), float(colonnes[1][i])) for i, k in enumerate(touches)}
        # per frame, two key states must move the track differently: a drift moves it the same under any key
        vecteurs = [(0., 0.)]+list(W.values())
        contraste = max(math.hypot(a[0]-b[0], a[1]-b[1]) for a in vecteurs for b in vecteurs)
        if contraste < CONTRASTE26:
            return None
        compte = {k: int(sum(1 for ligne, p in zip(X, pousse) if p and ligne[i] > 0)) for i, k in enumerate(touches)}
        sans = {k: int(sum(1 for ligne, p, c in zip(X, pousse, cam) if p and ligne[i] > 0 and not c))
                for i, k in enumerate(touches)}
        consensus = {}
        for k, vus in seules.items():
            francs = [v for v in vus if v is not None]
            if len(vus) >= 6 and francs:
                commun = max(set(francs), key=francs.count)
                if francs.count(commun) >= .85*len(vus) and (r2[0 if commun[0] else 1] >= R2_INVERSION26):
                    consensus[k] = commun
        directs = {}
        for k, vus in pures.items():                        # what a key does when it is the only one held
            if len(vus) >= 4:
                mx, my = float(np.median([v[0] for v in vus])), float(np.median([v[1] for v in vus]))
                mx, my = (mx if r2[0] >= .5 else 0.), (my if r2[1] >= .5 else 0.)   # only what the keys explain
                norme = math.hypot(mx, my)
                proches = sum(math.hypot(v[0]-mx, v[1]-my) <= .5*norme+.3 for v in vus)
                if norme >= CONTRASTE26 and proches >= .75*len(vus):
                    directs[k] = (mx, my)
        # two keys that move the track the same way are no keys at all: the track drifts by itself. And a
        # track that three keys or more move along one single line is being led, not driven: something that
        # chases the player turns as the player turns, and four keys drive a player over a plane
        mesures = [w for w in {**W, **directs}.values() if math.hypot(*w) >= CONTRASTE26]
        for i, a in enumerate(mesures):
            for b in mesures[i+1:]:
                if math.hypot(a[0]-b[0], a[1]-b[1]) < .35*max(math.hypot(*a), math.hypot(*b)):
                    return None
        if len(mesures) >= 3:
            valeurs = np.linalg.svd(np.array(mesures), compute_uv=False)
            if valeurs[1] < .35*valeurs[0]:                 # every key along one line
                return None
        # a robust fit forgives the samples a wrong motor delay misplaces: count them, they tell the delay
        prevu = X @ np.array([colonnes[0], colonnes[1]]).T
        erreur = np.hypot(*(Y-prevu).T)
        net = float((erreur <= .35*np.hypot(*prevu.T)+self.seuil).mean())
        return Jugement26(ident, max(r2), W, compte, consensus, directs, transitions, net)

    def _ressemble(self, p):
        """Does this track look like the player already known? Unknown player: any track may be it."""
        if self.apparence is None:
            return True
        rgb, aire, _ = self.apparence
        return max(abs(a-b) for a, b in zip(p.rgb, rgb)) <= 60 and .4 <= p.aire/max(aire, 1.) <= 2.5

    def juger(self, pistes, t=0.):
        """Name the player among the tracks; returns its identity or None."""
        vivants = {p.id: p for p in pistes if not p.perdu and not p.texte and not p.decor and p.age >= AGE_STABLE26}
        if self.avatar is not None and self.avatar not in vivants:
            self.avatar, self.douteux, self.sourd = None, False, 0
        if self.avatar is not None:
            self.vu_t = t
        # once the player is known by sight, another-looking track may take its place only after 3 s without it
        libres = t-self.vu_t >= 3.
        # the player travels: a shape that jitters where it stands (a pad something walks over) is not it
        candidats = [i for i, p in vivants.items() if p.course >= max(1.5*max(p.l, p.h), 8.)]
        retard = self.delai
        # what chases the player moves when the player moves, but late and loosely: the player is the track
        # the keys predict sample by sample, so candidates are ranked by fit times the share predicted
        meilleurs = sorted((j for j in (self._juger(i, retard) for i in candidats) if j is not None and j.net >= NET26),
                           key=lambda j: -j.r2*j.net)
        # the motor delay is the shift under which the fewest samples are misplaced; it is measured on the
        # first five actions, one measure per new change of keys
        if meilleurs and self.retard_n < 5 and meilleurs[0].transitions >= self.retard_n+TRANSITIONS26:
            essais = {retard: meilleurs[0]}
            for autre in (0, 1, 2):
                if autre not in essais:
                    j = self._juger(meilleurs[0].piste, autre)
                    if j is not None:
                        essais[autre] = j
            gagnant = max(essais, key=lambda r: (round(essais[r].net, 2), round(essais[r].r2, 2), -r))
            if essais[gagnant].r2 >= R2_AVATAR26:
                self.retard_mesure(gagnant)
                if self.delai in essais and self.delai != retard:
                    meilleurs = [essais[self.delai]]+meilleurs[1:]
        if meilleurs and meilleurs[0].r2 >= R2_AVATAR26:
            j = meilleurs[0]
            actuel = next((m.r2 for m in meilleurs if m.piste == self.avatar), None)
            autre = self.avatar is not None and j.piste != self.avatar
            # another track takes the player's place only on clearly better evidence, and one that does not
            # look like the player known so far only on excellent evidence or after 3 s without the player
            admis = not autre or (j.r2 >= R2_INVERSION26 and (actuel is None or j.r2 > actuel+.1))
            if admis and not self._ressemble(vivants[j.piste]) and not (libres or j.r2 >= .9):
                admis = False
            if admis:
                if autre or self.avatar is None and not self._ressemble(vivants[j.piste]):
                    self.apparence = None                    # a new look: the old one no longer gates
                self.avatar, self.jugement = j.piste, j
                self.douteux, self.sourd = False, 0
                self.refuses.pop(j.piste, None)
                plus_vif = max((math.hypot(*w) for w in j.W.values()), default=0.)
                for k, w in j.W.items():                    # the fit gives a first idea of a key, nothing more
                    if (k not in j.directs and k not in self.W and j.n.get(k, 0) >= 3
                            and math.hypot(*w) >= max(CONTRASTE26, .35*plus_vif)):
                        self.W[k], self.n[k] = w, j.n[k]
                for k, w in j.directs.items():              # measured alone: the evidence that settles it
                    self._retenir(k, w)
                self._prouver(j)
        if self.avatar is not None and self.douteux and self.sourd >= DOUTE26:
            self.refuses[self.avatar] = t+REFUS_S26          # deaf to the keys that move the player: a look-alike
            self.avatar, self.douteux, self.sourd = None, False, 0
        if self.avatar is None and self.apparence is not None and self.W:
            rgb, aire, xy = self.apparence
            semblables = [p for p in vivants.values() if max(abs(a-b) for a, b in zip(p.rgb, rgb)) <= 40
                          and .5 <= p.aire/max(aire, 1.) <= 2. and self.refuses.get(p.id, -1.) <= t]
            if len(semblables) == 1 or (semblables and xy is not None):
                self.avatar = min(semblables, key=lambda p: math.hypot(p.x-xy[0], p.y-xy[1]) if xy else 0).id
                self.douteux, self.sourd = True, 0
        if self.avatar is not None:
            p = vivants[self.avatar]
            self.apparence = (p.rgb, p.aire, (p.x, p.y))
        return self.avatar

    def _retenir(self, touche, w):
        """Keep what a key does when it is held alone. It refines a measure it agrees with, replaces one it
        contradicts (keys pressed together against a wall mislead a fit), and never overrides a proof."""
        prouve = self.preuves.get(touche)
        if prouve is not None and sens26(w) != prouve:
            return
        ancien = self.W.get(touche)
        if ancien is not None:
            na, nw = math.hypot(*ancien), math.hypot(*w)
            if (ancien[0]*w[0]+ancien[1]*w[1]) >= .5*na*nw and .5 <= nw/max(na, 1e-9) <= 2.:
                w = (ancien[0]+.3*(w[0]-ancien[0]), ancien[1]+.3*(w[1]-ancien[1]))
        self.W[touche] = w
        self.n[touche] = max(self.n.get(touche, 0), 6)

    def _prouver(self, j):
        """A direction is asserted for a key only when six of its pushes alone, without camera, agree at 85 %,
        the fit explains that axis, no two keys of a family go the same way, and the same reading comes eight
        judgments in a row. Gravity, glide, a camera pan or a turning ship never get there."""
        if j.r2 < R2_INVERSION26 or self.rotation:
            self._candidats = {}
            return
        lecture = {k: s for k, s in j.consensus.items() if sens26(j.W.get(k, (0., 0.))) == s}
        for famille in (("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"), ("a", "d", "w", "s")):
            vues = [lecture[k] for k in famille if k in lecture]
            if len(vues) != len(set(vues)):
                lecture = {k: s for k, s in lecture.items() if k not in famille}
        # each key keeps its own count: a reading must come eight times in a row for that key
        self._candidats = {k: (s, self._candidats[k][1]+1 if self._candidats.get(k, (None,))[0] == s else 1)
                           for k, s in lecture.items()}
        for k, (s, n) in self._candidats.items():
            if n >= 8:
                famille = [a for a in self.preuves if a != k and a.startswith("Arrow") == k.startswith("Arrow")]
                if all(self.preuves[a] != s for a in famille):
                    self.preuves[k] = s

    def retard_mesure(self, frames):
        """One measured motor delay; only the first five count (Kalman, one dimension)."""
        if self.retard_n >= 5:
            return
        self.retard_n += 1
        p = self.retard_p+.01
        gain = p/(p+1.)
        self.retard += gain*(frames-self.retard)
        self.retard_p = (1-gain)*p

    def anormales(self):
        """Keys proven to move the player another way than their name says: {key: measured direction}."""
        return {k: s for k, s in self.preuves.items() if s != AXES26[k]}

    def physique(self, touche):
        """The key to press so that the player goes where `touche` says (transparent translation)."""
        if touche not in AXES26 or not self.anormales():
            return touche
        voulu = AXES26[touche]
        famille = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown") if touche.startswith("Arrow") else "adws"
        for k in famille:
            if self.preuves.get(k) == voulu:
                return k
        return touche

    def texte(self):
        return ", ".join(f"{k}->{NOMS_SENS26[s]} "
                         f"{'[INVERTED]' if s == (-AXES26[k][0], -AXES26[k][1]) else '[REMAPPED]'}"
                         for k, s in self.anormales().items())


def sens26(w):
    """Cardinal direction of a displacement, or None when it is not clearly along one axis."""
    dx, dy = w
    if abs(dx) >= 1.7*abs(dy) and abs(dx) > 0:
        return (1 if dx > 0 else -1, 0)
    if abs(dy) >= 1.7*abs(dx) and abs(dy) > 0:
        return (0, 1 if dy > 0 else -1)
    return None


class Rotation26:
    """A ship that turns and thrusts is not an inverted axis: side keys change the heading, the forward key
    changes the speed. Seen on enough samples, it forbids any [INVERTED] claim and the linear servo."""

    def __init__(self):
        self.cap = deque(maxlen=24)          # (signed side input, heading change)
        self.poussee = deque(maxlen=24)      # (forward input, speed change)
        self.avant = None

    def observer(self, vx, vy, usage):
        vitesse = math.hypot(vx, vy)
        cap = math.atan2(vy, vx) if vitesse > 4. else None
        if self.avant is not None:
            v0, c0 = self.avant
            cote = usage.get("ArrowRight", 0)+usage.get("d", 0)-usage.get("ArrowLeft", 0)-usage.get("a", 0)
            if cap is not None and c0 is not None:
                delta = (cap-c0+math.pi) % (2*math.pi)-math.pi
                self.cap.append((cote, delta))
            self.poussee.append((usage.get("ArrowUp", 0)+usage.get("w", 0), vitesse-v0))
        self.avant = (vitesse, cap)

    @staticmethod
    def _correlation(paires):
        if len(paires) < 8:
            return 0.
        a, b = np.array(paires, float).T
        if a.std() < 1e-6 or b.std() < 1e-6:
            return 0.
        return float(np.corrcoef(a, b)[0, 1])

    @property
    def prouvee(self):
        return abs(self._correlation(self.cap)) >= .7 and self._correlation(self.poussee) >= .5


# ---- keys ----

class KeyState26:
    """The set of keys the agent wants down. Opposite directions never coexist: the newer one wins."""

    def __init__(self):
        self.touches = ()

    def poser(self, touches):
        gardees = []
        for k in touches:                                   # later keys win over their opposites
            for a, b in GROUPES26:
                autre = b if k in a else a if k in b else None
                if autre:
                    gardees = [g for g in gardees if g not in autre]
            if k not in gardees:
                gardees.append(k)
        self.touches = tuple(gardees[:8])
        return self.touches

    @staticmethod
    def liberer():
        """RELEASE_ALL: one 50 ms step that holds nothing."""
        return [{"keys": [], "buttons": [], "duration_frames": 1}]


# ---- the verbs ----

@dataclass(frozen=True)
class Ordre26:
    """One reply of the model: at most one movement verb, one pointer verb, and raw commands."""
    mouvement: tuple | None = None     # ("to", id) | ("avoid",) | ("goto", (x, y)) | ("keys", (k, ...), ms)
    pointeur: tuple | None = None      # ("aim", id) | ("click", k)
    brut: tuple = ()                   # Op21 commands of the raw language
    texte: str = ""

    @property
    def macro(self):
        return self.mouvement is not None or self.pointeur is not None


VERBE26 = re.compile(r"^\s*(TO|AVOID|AIM|CLICK|GOTO)\b\s*(.*)$", re.I)
ENTITE26 = re.compile(r"^[E#]?\s*(\d{1,3})\b", re.I)


def lire26(texte, *, macros=True, souris=True):
    """A reply -> Ordre26, or None when no part of it is a command."""
    ligne = next((l for l in (texte or "").replace("`", " ").splitlines() if l.strip()), "")
    ligne = re.sub(r"^\s*(?:ACT|CMD|COMMANDS?)\s*:\s*", "", ligne, flags=re.I)
    mouvement = pointeur = None
    brut, ecrit = [], []
    for partie in ligne.split(";")[:4]:
        partie = partie.strip()
        verbe = VERBE26.match(partie) if macros else None
        if verbe and not (verbe[1].upper() == "CLICK" and "#" not in verbe[2] and len(re.findall(r"\d+", verbe[2])) >= 2):
            nom, reste = verbe[1].upper(), verbe[2].strip()
            cible = ENTITE26.match(reste)
            if nom == "AVOID" and mouvement is None:
                mouvement = ("avoid",)
                ecrit.append("AVOID")
            elif nom == "TO" and cible and mouvement is None:
                mouvement = ("to", int(cible[1]))
                ecrit.append(f"TO E{cible[1]}")
            elif nom == "AIM" and cible and pointeur is None and souris:
                pointeur = ("aim", int(cible[1]))
                ecrit.append(f"AIM E{cible[1]}")
            elif nom == "CLICK" and cible and pointeur is None and souris:
                pointeur = ("click", int(cible[1]))
                ecrit.append(f"CLICK #{cible[1]}")
            elif nom == "GOTO" and mouvement is None:
                nombres = re.findall(r"\d+", reste)
                if len(nombres) >= 2:
                    xy = (min(999, int(nombres[0])), min(999, int(nombres[1])))
                    mouvement = ("goto", xy)
                    ecrit.append(f"GOTO {xy[0]} {xy[1]}")
            continue
        ops = lire21(partie)
        if not souris:
            ops = [o for o in ops if not (o.xy or o.boutons)]
        if ops and (mouvement is not None or pointeur is not None) and ops[0].nom == "tenir" and ops[0].touches:
            if mouvement is None:
                mouvement = ("keys", ops[0].touches, ops[0].ms)
                ecrit.append("hold "+"+".join(ops[0].touches)+("" if ops[0].ms is None else f" {ops[0].ms}"))
            continue
        brut.extend(ops)
    if mouvement is None and pointeur is None and not brut:
        return None
    if mouvement is not None or pointeur is not None:
        brut = []
    return Ordre26(mouvement, pointeur, tuple(brut[:6]), "; ".join(ecrit))


def avance26(tireur, cible, vitesse_cible, v_proj):
    """Lead time (seconds) for a shot of speed v_proj to meet a moving target; 0 when there is none."""
    rx, ry = cible[0]-tireur[0], cible[1]-tireur[1]
    vx, vy = vitesse_cible
    a = vx*vx+vy*vy-v_proj*v_proj
    b = 2*(rx*vx+ry*vy)
    c = rx*rx+ry*ry
    if abs(a) < 1e-9:
        t = -c/b if b < 0 else 0.
    else:
        delta = b*b-4*a*c
        if delta < 0:
            return 0.
        racines = [(-b-math.sqrt(delta))/(2*a), (-b+math.sqrt(delta))/(2*a)]
        positives = [r for r in racines if r > 0]
        t = min(positives) if positives else 0.
    return max(0., min(AVANCE_MAX26, t))


class Balistique26:
    """Speed of the player's shots, trusted only after three shots seen leaving the player at a steady speed."""

    def __init__(self):
        self.vitesses, self.vus = deque(maxlen=8), set()

    def observer(self, pistes, avatar, tir):
        if avatar is None or not tir:
            return
        for p in pistes:
            if p.id in self.vus or p.id == avatar.id or p.age < AGE_STABLE26 or p.age > 8 or p.vitesse < 40.:
                continue
            depart = math.hypot(p.x0-avatar.x, p.y0-avatar.y)
            fuit = (p.x-avatar.x)*p.vx+(p.y-avatar.y)*p.vy > 0
            if depart <= 1.5*max(avatar.l, avatar.h)+6. and fuit:
                self.vus.add(p.id)
                self.vitesses.append(p.vitesse)
        if len(self.vus) > 200:
            self.vus = set(list(self.vus)[-100:])

    @property
    def vitesse(self):
        if len(self.vitesses) < 3:
            return None
        moyenne = float(np.mean(self.vitesses))
        return moyenne if float(np.std(self.vitesses)) < .25*moyenne else None


class Grille26:
    """Where a grid-stepping player is and which steps were refused there: measured walls only."""

    def __init__(self):
        self.pas = {}                        # key -> (dx, dy) of one step, analysis pixels
        self.murs = set()                    # (cell, key)
        self.origine = None

    def apprendre(self, touche, dx, dy):
        if math.hypot(dx, dy) >= 3.:
            ancien = self.pas.get(touche)
            self.pas[touche] = (dx, dy) if ancien is None else (.5*(ancien[0]+dx), .5*(ancien[1]+dy))

    def maille(self):
        """Size of a cell (x, y), from the steps measured so far."""
        xs = [abs(d[0]) for d in self.pas.values() if abs(d[0]) >= 3. and abs(d[0]) > 2*abs(d[1])]
        ys = [abs(d[1]) for d in self.pas.values() if abs(d[1]) >= 3. and abs(d[1]) > 2*abs(d[0])]
        if not xs and not ys:
            return None
        mx = float(np.median(xs)) if xs else float(np.median(ys))
        my = float(np.median(ys)) if ys else float(np.median(xs))
        return mx, my

    def cellule(self, x, y):
        maille = self.maille()
        if maille is None:
            return None
        if self.origine is None:
            self.origine = (x, y)
        return round((x-self.origine[0])/maille[0]), round((y-self.origine[1])/maille[1])

    def mur(self, x, y, touche):
        cellule = self.cellule(x, y)
        if cellule is not None:
            self.murs.add((cellule, touche))
            if len(self.murs) > 600:
                self.murs.pop()

    def bloquees(self, x, y, touches):
        cellule = self.cellule(x, y)
        return [k for k in touches if cellule is not None and (cellule, k) in self.murs]

    def chemin(self, depart, but, touches, limite=40):
        """First key of a shortest path of steps from `depart` to `but` that avoids the measured walls."""
        sens = {}
        for k in touches:
            d = self.pas.get(k)
            s = sens26(d) if d else AXES26.get(k)
            if s is not None and s not in sens.values():
                sens[k] = s
        if not sens or depart == but:
            return None
        vus, file = {depart: None}, deque([depart])
        while file:
            ici = file.popleft()
            if ici == but:
                break
            for k, (sx, sy) in sens.items():
                la = (ici[0]+sx, ici[1]+sy)
                if (ici, k) in self.murs or la in vus or max(abs(la[0]-depart[0]), abs(la[1]-depart[1])) > limite:
                    continue
                vus[la] = (ici, k)
                file.append(la)
        if but not in vus:
            return None
        ici = but
        while vus[ici][0] != depart:
            ici = vus[ici][0]
        return vus[ici][1]


class Pilote26:
    """Plays one Ordre26 until it ends: every decision it returns the 250 ms micro-sequence that follows."""

    def __init__(self, vision, causal, mapper):
        self.vision, self.causal, self.mapper = vision, causal, mapper
        self.cles, self.balistique, self.grille = KeyState26(), Balistique26(), Grille26()
        self.ordre, self.depuis = None, 0.
        self.fuite, self.fuite_t = None, -1.
        self.discret = False
        self.attente_pas = None              # (key, x, y, t) of the grid step being verified
        self.raison = ""
        self.compte = {}
        self.clique = None
        self.sans_avatar = None
        self.inconnues, self.repere = [], None
        self.essai, self.essai_fin, self.essai_n = None, -1., 0

    # -- life cycle
    def prendre(self, ordre, t):
        self.ordre, self.depuis, self.raison, self.clique, self.sans_avatar = ordre, t, "", None, None
        self.repere = None
        self.compte[ordre.mouvement[0] if ordre.mouvement else ordre.pointeur[0]] = self.compte.get(
            ordre.mouvement[0] if ordre.mouvement else ordre.pointeur[0], 0)+1

    def finir(self, raison):
        self.ordre, self.raison, self.attente_pas = None, raison, None
        self.cles.poser(())

    @property
    def actif(self):
        return self.ordre is not None

    # -- geometry
    def _avatar(self):
        return self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None

    def _vecteurs(self, touches):
        """Displacement per frame of each direction key, analysis pixels.

        A measured key is used as measured. While every measured key goes the way its name says, a key not
        measured yet is given a prior: the opposite of its measured opposite, else its nominal direction at
        the speed of the measured keys. As soon as one key is seen to go another way, nothing is assumed of
        the others: they are pressed to be measured (see _explorer)."""
        W = self.causal.W
        fleches = [k for k in touches if k.startswith("Arrow")]
        lettres = [k for k in touches if not k.startswith("Arrow")]
        # one family of keys only: two keys that do the same thing cannot be told apart by their effect
        touches = max((fleches, lettres), key=lambda f: (sum(k in W for k in f), len(f)))
        connus = {k: W[k] for k in touches if k in W and math.hypot(*W[k]) >= CONTRASTE26}
        if not connus:
            return {}
        allure = float(np.median([math.hypot(*w) for w in connus.values()]))
        pris = {sens26(w) for w in connus.values()}
        vecteurs = dict(connus)
        self.inconnues = [k for k in touches if k in AXES26 and k not in connus]
        if any(sens26(w) != AXES26[k] for k, w in connus.items()):
            return vecteurs                                  # a mapping that is not nominal: assume nothing
        for k in touches:
            if k in vecteurs or k not in AXES26:
                continue
            oppose = connus.get(OPPOSEES26[k])
            if oppose is not None:
                vecteurs[k] = (-oppose[0], -oppose[1])
            elif AXES26[k] not in pris:
                vecteurs[k] = (AXES26[k][0]*allure, AXES26[k][1]*allure)
        return vecteurs

    def _explorer(self, plan, avatar, but, t):
        """A walk that cannot close on its target with the keys known presses one never measured.

        It is held for 0.4 s, the time to measure it; the next one is tried if the walk is still stuck."""
        if not self.inconnues:
            return plan
        distance = math.hypot(but[0]-avatar.x, but[1]-avatar.y)
        if self.repere is None or t-self.repere[0] > 1.2:
            bloque = self.repere is not None and distance > self.repere[1]-2.     # no progress in 1.2 s
            self.repere = (t, distance)
            if bloque and t >= self.essai_fin:
                self.essai, self.essai_fin = self.inconnues[self.essai_n % len(self.inconnues)], t+.4
                self.essai_n += 1
        if not plan[0] and t >= self.essai_fin:                # the known keys offer nothing at all
            self.essai, self.essai_fin = self.inconnues[self.essai_n % len(self.inconnues)], t+.4
            self.essai_n += 1
        if t < self.essai_fin and self.essai in self.inconnues:
            return [(self.essai,)]*PAS26
        return plan

    def _combinaisons(self, vecteurs):
        """Key sets worth trying: nothing, each key, each pair of keys that are not opposed."""
        cles = list(vecteurs)
        combos = [((), (0., 0.))]+[((k,), vecteurs[k]) for k in cles]
        for i, a in enumerate(cles):
            for b in cles[i+1:]:
                va, vb = vecteurs[a], vecteurs[b]
                if va[0]*vb[0]+va[1]*vb[1] > -.5*math.hypot(*va)*math.hypot(*vb) and abs(
                        va[0]*vb[1]-va[1]*vb[0]) > .3*math.hypot(*va)*math.hypot(*vb):
                    combos.append(((a, b), (va[0]+vb[0], va[1]+vb[1])))
        return combos

    def _dangers(self, avatar, sauf=()):
        """Tracks to stay away from: the species proven dangerous, else whatever moves and is not known to pay."""
        especes = self.vision.especes
        pistes = [p for p in self.vision.suivi.pistes if p.id != avatar.id and p.id not in sauf and not p.texte
                  and not p.decor and p.perdu <= PERDU_VERBE26 and p.age >= 2]
        prouves = [p for p in pistes if especes.danger(p.espece)]
        if prouves:
            return prouves, True
        return [p for p in pistes if p.vitesse >= 8. and not especes.bonus(p.espece)], False

    def _risque(self, x, y, k, dangers, avatar):
        """Risk of being at (x, y) k frames after the action takes effect."""
        t = (EFFET26+k)*SIM_DT26
        risque = 0.
        for p in dangers:
            px, py = p.prevoir(t)
            marge = (max(p.l, p.h)+max(avatar.l, avatar.h))/2+3.
            d = math.hypot(px-x, py-y)
            if d < 3*marge:
                risque += (3*marge-d)**2/(marge*marge)*(4. if d < marge else 1.)
        x0, y0, x1, y1 = self.mapper.roi_analyse()
        bord = min(x-x0, x1-x, y-y0, y1-y)
        limite = max(avatar.l, avatar.h)*1.5
        if bord < limite:
            risque += 2.*((limite-bord)/limite)**2          # a corner is not a refuge
        return risque

    def ttc(self):
        """Seconds before the closest danger reaches the player on its present course (inf when none)."""
        avatar = self._avatar()
        if avatar is None:
            return math.inf
        dangers, _ = self._dangers(avatar)
        meilleur = math.inf
        for p in dangers:
            rx, ry = p.x-avatar.x, p.y-avatar.y
            vx, vy = p.vx-avatar.vx, p.vy-avatar.vy
            approche = -(rx*vx+ry*vy)
            if approche <= 0:
                continue
            v2 = vx*vx+vy*vy
            t = approche/v2
            passe = math.hypot(rx+vx*t, ry+vy*t)
            if passe < (max(p.l, p.h)+max(avatar.l, avatar.h))/2+4.:
                meilleur = min(meilleur, max(0., t-((max(p.l, p.h)+max(avatar.l, avatar.h))/2)/math.sqrt(v2)))
        return meilleur

    # -- one decision
    def piloter(self, t, touches, bouton_actuel=False):
        """The micro-sequence for the next 250 ms, as a list of steps in native pixels; None: the order ended."""
        ordre = self.ordre
        if ordre is None:
            return None
        avatar = self._avatar()
        self.balistique.observer(self.vision.suivi.pistes, avatar, bouton_actuel)
        pointeurs, boutons = [None]*PAS26, ()
        if ordre.pointeur is not None:
            genre, numero = ordre.pointeur
            cible = self.vision.piste(numero)
            if cible is None or cible.perdu > PERDU_VERBE26:
                return self._arret("target lost")
            boutons = ("left",)
            v_proj = self.balistique.vitesse
            for k in range(PAS26):
                dt = (EFFET26+k)*SIM_DT26
                x, y = cible.prevoir(dt)
                if v_proj and avatar is not None:
                    x, y = cible.prevoir(dt+avance26((avatar.x, avatar.y), (x, y), (cible.vx, cible.vy), v_proj))
                pointeurs[k] = self._natif(x, y)
        plan = [()]*PAS26
        if ordre.mouvement is not None:
            genre = ordre.mouvement[0]
            if genre == "keys":
                ms = ordre.mouvement[2]
                if ms is not None and (t-self.depuis)*1000 >= ms:
                    if ordre.pointeur is None:
                        return self._arret("done")
                    plan = [()]*PAS26
                else:
                    plan = [tuple(self.causal.physique(k) for k in ordre.mouvement[1])]*PAS26
            else:
                if avatar is None:
                    # the player blinks, is hidden or respawns: wait for it half a second, hands off the keys
                    if self.sans_avatar is None:
                        self.sans_avatar = t
                    if t-self.sans_avatar > .5:
                        return self._arret("player not located")
                    return [{"keys": [], "buttons": list(boutons), "duration_frames": PAS26,
                             **({"x": pointeurs[0][0], "y": pointeurs[0][1]} if pointeurs[0] else {})}]
                self.sans_avatar = None
                vecteurs = self._vecteurs(touches)
                if not vecteurs:
                    return self._arret("no key is known to move the player")
                if genre == "avoid":
                    plan = self._fuir(avatar, vecteurs, t)
                else:
                    if genre == "to":
                        cible = self.vision.piste(ordre.mouvement[1])
                        if cible is None or cible.perdu > PERDU_VERBE26:
                            return self._arret("target lost" if t-self.depuis > .3 else "no such entity")
                        but, rayon, vitesse = (cible.x, cible.y), (max(cible.l, cible.h)+max(avatar.l, avatar.h))/4, (
                            cible.vx, cible.vy)
                        sauf = (cible.id,)
                    else:
                        gx, gy = self.mapper.grille_vers_natif(*ordre.mouvement[1])
                        but, rayon, vitesse, sauf = self.mapper.natif_vers_analyse(gx, gy), max(avatar.l, avatar.h)/3, (
                            0., 0.), ()
                    if self.discret:
                        return self._marcher(avatar, but, rayon, touches, t)
                    plan = self._rallier(avatar, but, vitesse, rayon, vecteurs, sauf)
                    if plan is None:
                        return self._arret("reached")
                    plan = self._explorer(plan, avatar, but, t)
        etapes = []
        for k in range(PAS26):
            cles = self.cles.poser(plan[k])
            etape = {"keys": list(cles), "buttons": list(boutons), "duration_frames": 1}
            if pointeurs[k] is not None:
                etape["x"], etape["y"] = pointeurs[k]
            if etapes and etapes[-1]["keys"] == etape["keys"] and etapes[-1]["buttons"] == etape["buttons"] and (
                    etapes[-1].get("x"), etapes[-1].get("y")) == (etape.get("x"), etape.get("y")):
                etapes[-1]["duration_frames"] += 1
            else:
                etapes.append(etape)
        return etapes

    def _arret(self, raison):
        self.finir(raison)
        return None

    def _natif(self, x, y):
        x0, y0, x1, y1 = self.mapper.roi_analyse()
        x, y = max(x0, min(x1-1, x)), max(y0, min(y1-1, y))               # a target is never aimed off the game
        nx, ny = self.mapper.analyse_vers_natif(x, y)
        return (max(0, min(self.mapper.largeur-1, int(round(nx)))),
                max(0, min(self.mapper.hauteur-1, int(round(ny)))))

    def _rallier(self, avatar, but, vitesse, rayon, vecteurs, sauf):
        """Keys for each sub-step that close on a moving point, around the proven dangers."""
        combos = self._combinaisons(vecteurs)
        dangers, prouves = self._dangers(avatar, sauf)
        if not prouves:
            dangers = []
        x, y = avatar.prevoir(EFFET26*SIM_DT26)
        plan = []
        for k in range(PAS26):
            dt = (EFFET26+k)*SIM_DT26
            bx, by = but[0]+vitesse[0]*dt, but[1]+vitesse[1]*dt
            if math.hypot(bx-x, by-y) <= rayon:
                if k == 0:
                    return None
                plan.append(())
                continue
            meilleur, cout = (), math.inf
            for cles, (dx, dy) in combos:
                nx, ny = self._borner(x+dx, y+dy, avatar)
                c = math.hypot(bx-nx, by-ny)+(4.*self._risque(nx, ny, k+1, dangers, avatar) if dangers else 0.)
                if c < cout-1e-9:
                    meilleur, cout = cles, c
            plan.append(meilleur)
            dx, dy = next(v for c, v in combos if c == meilleur)
            x, y = self._borner(x+dx, y+dy, avatar)
        return plan

    def _borner(self, x, y, avatar):
        """The player does not leave the game area: pushing into an edge goes nowhere."""
        x0, y0, x1, y1 = self.mapper.roi_analyse()
        return (max(x0+avatar.l/2, min(x1-avatar.l/2, x)), max(y0+avatar.h/2, min(y1-avatar.h/2, y)))

    def _fuir(self, avatar, vecteurs, t):
        """One escape direction for the whole micro-sequence: the one whose path stays furthest from danger."""
        combos = self._combinaisons(vecteurs)
        dangers, _ = self._dangers(avatar)
        x0, y0 = avatar.prevoir(EFFET26*SIM_DT26)
        notes = {}
        for cles, (dx, dy) in combos:
            if cles and self.causal.bloque >= 2 and cles == self.fuite:
                continue                                    # pushing there does not move: a wall
            risque, x, y = 0., x0, y0
            for k in range(1, 9):                           # 400 ms ahead
                x, y = self._borner(x+dx, y+dy, avatar)
                risque = max(risque, self._risque(x, y, k, dangers, avatar))
            # a key that pushes into an edge moves nothing: it is no escape
            immobile = cles and math.hypot(x-x0, y-y0) < .5*math.hypot(dx, dy)
            notes[cles] = risque+(.02 if cles else 0.)+(1e3 if immobile else 0.)
        if not notes:
            return [()]*PAS26
        choix = min(notes, key=lambda c: (notes[c], len(c)))
        if self.fuite in notes and choix != self.fuite and (
                t-self.fuite_t < PAUSE_AVOID26 or notes[self.fuite] <= 1.15*notes[choix]+.05):
            choix = self.fuite                              # no dithering between two equal escapes
        if choix != self.fuite:
            self.fuite, self.fuite_t = choix, t
        return [choix]*PAS26

    def _marcher(self, avatar, but, rayon, touches, t):
        """A grid game: one verified step at a time toward the target, around the walls measured so far."""
        if self.attente_pas is not None:
            touche, x, y, quand = self.attente_pas
            if t-quand < .35:
                return []                                   # the step is still playing
            self.attente_pas = None
            dx, dy = avatar.x-x, avatar.y-y
            if math.hypot(dx, dy) < 3.:
                self.grille.mur(x, y, touche)
            else:
                self.grille.apprendre(touche, dx, dy)
        maille = self.grille.maille()
        if maille is None:
            maille = (max(avatar.l, 4.), max(avatar.h, 4.))
        if abs(but[0]-avatar.x) <= maille[0]*.5 and abs(but[1]-avatar.y) <= maille[1]*.5:
            return self._arret("reached")
        ici = self.grille.cellule(avatar.x, avatar.y) or (0, 0)
        la = (ici[0]+round((but[0]-avatar.x)/maille[0]), ici[1]+round((but[1]-avatar.y)/maille[1]))
        touche = self.grille.chemin(ici, la, [k for k in touches if k in AXES26])
        if touche is None:
            return self._arret("no path")
        self.attente_pas = (touche, avatar.x, avatar.y, t)
        physique = self.causal.physique(touche)
        return [{"keys": [physique], "buttons": [], "duration_frames": 2}, {"keys": [], "buttons": [], "duration_frames": 0}]


# ---- probes: passive first ----

class Sondes26:
    """Scripted inputs are a last resort: none while the game answers, input-dynamics after three inputs that
    changed nothing, one untried key every 5 s only on a long calm stagnation."""

    def __init__(self, controles, directions, souris):
        mots = re.findall(r"\b(?:Space|Enter|Shift|Tab|[A-Za-z0-9])\b", controles or "")
        self.touches = list(dict.fromkeys(k for k in (touche21(m) for m in mots if len(m) > 1 or m.isupper()
                                                      or m.isdigit()) if k and k not in AXES26))[:8]
        self.directions, self.souris = tuple(directions), souris
        self.sans_effet, self.dynamique_i, self.essayees = 0, 0, set()
        self.derniere = -10.
        self.reponse = False                 # the game has answered an input at least once

    def effet(self, cellules):
        """Call when the effect of an input is known: how many cells it changed."""
        if cellules:
            self.sans_effet, self.reponse = 0, True
        else:
            self.sans_effet += 1

    def proposer(self, t, *, jeu_s, stagnation_s, ttc):
        """A probe as Op21 commands, or None."""
        if jeu_s < 8. and self.reponse:
            return None
        if self.sans_effet >= 3 and t-self.derniere >= 1.:
            self.derniere, self.sans_effet = t, 0
            choix = [Op21("tenir", touches=(k,), ms=500) for k in self.directions]
            if self.souris:
                choix.append(Op21("glisser", (350, 500), (650, 500)))
            if not choix:
                return None
            self.dynamique_i += 1
            return [choix[(self.dynamique_i-1) % len(choix)]]
        if stagnation_s >= 10. and ttc > 2. and t-self.derniere >= 5.:
            restantes = [k for k in self.touches if k not in self.essayees]
            if restantes:
                self.derniere = t
                self.essayees.add(restantes[0])
                return [Op21("appui", touches=(restantes[0],))]
        return None
