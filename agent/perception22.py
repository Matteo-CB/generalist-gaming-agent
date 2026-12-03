"""Phase 22 perception: what changed between two frames, what moves on its own, what our keys move.

One 160x100 copy of the frame, a few milliseconds a step on a CPU. A change is cut into patches; each patch gets
where it went (the contrast of its pixels against the ring around it, before and after), patches are chained
into tracks, and the track whose moves depend on the key held is the avatar. Nothing here knows a game."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont


LARGEUR22, HAUTEUR22 = 160, 100   # the analysis frame, whatever the screen
CASE22 = 4                        # its pixels per cell: 40 x 25 cells
PIXEL22 = 26                      # colour distance (0-255) of a changed pixel
CAMERA22 = .45                    # share of changed cells that is the whole view moving, not objects
SUR_PLACE22 = .006                # a patch that went less far than this (share of the frame) changed in place
HORLOGE22 = .5                    # a cell changing in place this often is a timer or an animation
OUBLI22 = .9                      # what a step keeps of that count
COMPTEUR22 = 8                    # cells of a patch at most for a counter
BORD_X22, BORD_Y22 = .12, .16     # a counter stands this close to an edge of the frame
ABSENT22 = .15                    # contrast before / after under which a thing was not there
PAIRES22 = 3                      # patches gone at once at most for a jump to be read
TACHES22 = 14                     # patches kept of one frame, the largest
RAYON22 = .09                     # a patch leaving from this close to a track's place continues it
PISTES22 = 14
DORMANCE22 = 20.                  # seconds a track that stopped moving keeps its place
ECHANTILLONS22 = 12               # moves kept of a track under one set of keys
REPOS22 = 3.                      # seconds a track that stopped is still seen standing
EFFET22 = .006                    # move (share of the frame, per step) a key adds to count
NET22 = 3.                        # and how many standard errors it must stand out by
VUES22 = 3                        # steps a key must have been seen held before anything is said of it
MOBILE22 = .05                    # speed (frame widths per second) of a thing that moves on its own
FROLE22 = .08                     # a thing passing closer than this to the avatar hits it
MARQUES22 = 6                     # movers drawn on the picture at most
DIRECTIONS22 = ("right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right")


@dataclass
class Scene22:
    delta: float = 1.             # mean change of the frame, 0..1
    cases: int = 0                # changed cells
    bouge: bool = True            # something changed that is not a timer
    camera: bool = False          # the whole view moved
    compteur: bool = False        # a small patch changed in place where nothing ticks: a score, a counter
    taches: list = field(default_factory=list)


def analyse22(image, boite=None):
    """The analysis copy of a frame."""
    return np.asarray(image.resize((LARGEUR22, HAUTEUR22), Image.BOX, box=boite), dtype=np.int16)


def _taches22(cases):
    """Changed cells grouped by contact, the largest groups first: lists of (row, column)."""
    reste = set(zip(*np.nonzero(cases)))
    groupes = []
    while reste:
        pile, groupe = [reste.pop()], []
        while pile:
            r, c = pile.pop()
            groupe.append((r, c))
            for voisin in ((r-1, c-1), (r-1, c), (r-1, c+1), (r, c-1), (r, c+1), (r+1, c-1), (r+1, c), (r+1, c+1)):
                if voisin in reste:
                    reste.remove(voisin)
                    pile.append(voisin)
        groupes.append(groupe)
    return sorted(groupes, key=len, reverse=True)[:TACHES22]


class Mouvement22:
    """Two frames in, the patches that changed out, each with where it went."""

    def __init__(self):
        self.avant = None
        self.place = np.zeros((HAUTEUR22//CASE22, LARGEUR22//CASE22), dtype=np.float32)

    def voir(self, petit):
        if self.avant is None:
            self.avant = petit
            return Scene22()
        avant, self.avant = self.avant, petit
        ecart = np.abs(petit-avant)
        pixels = (ecart[:, :, 0] > PIXEL22) | (ecart[:, :, 1] > PIXEL22) | (ecart[:, :, 2] > PIXEL22)
        cases = pixels.reshape(HAUTEUR22//CASE22, CASE22, LARGEUR22//CASE22, CASE22).sum((1, 3)) >= 2
        scene = Scene22(delta=float(ecart.mean())/255., cases=int(cases.sum()), bouge=False)
        self.place *= OUBLI22
        if scene.cases > CAMERA22*cases.size:
            scene.camera = scene.bouge = True
            return scene
        taches = [self._tache(groupe, pixels, avant, petit) for groupe in _taches22(cases)]
        # a thing that jumped left one patch where it was and one where it is: the two make one move
        partis = [x for x in taches if x["genre"] == "parti"]
        for venu in [x for x in taches if x["genre"] == "venu"]:
            pareils = [x for x in partis if .5 <= x["aire"]/venu["aire"] <= 2.]
            if pareils and len(partis) <= PAIRES22:
                parti = min(pareils, key=lambda x: math.hypot(x["x"]-venu["x"], x["y"]-venu["y"]))
                partis.remove(parti)
                taches.remove(parti)
                venu.update(dx=venu["x"]-parti["x"], dy=venu["y"]-parti["y"], genre="mobile")
        for tache in taches:
            groupe = tache.pop("groupe")
            tache["neuf"] = tache["genre"] == "venu"                # a thing that was not there: a shot, a block
            if tache["genre"] != "mobile":
                lignes, colonnes = zip(*groupe)
                habitude = float(self.place[lignes, colonnes].mean())
                self.place[lignes, colonnes] += 1.
                bord = min(tache["x"], 1-tache["x"]) < BORD_X22 or min(tache["y"], 1-tache["y"]) < BORD_Y22
                if habitude > HORLOGE22:
                    tache["genre"] = "horloge"
                elif len(groupe) <= COMPTEUR22 and bord:
                    tache["genre"] = "compteur"
                    scene.compteur = True
                else:
                    tache["genre"] = "place"
            scene.bouge = scene.bouge or tache["genre"] != "horloge"
            scene.taches.append(tache)
        return scene

    @staticmethod
    def _tache(groupe, pixels, avant, petit):
        """One patch: its box, where the thing is now and how far it came, all as shares of the frame. Its kind:
        'mobile' (it went somewhere), 'venu' (it was not there), 'parti' (it is gone), 'place' (it changed where
        it stands)."""
        lignes, colonnes = zip(*groupe)
        r0, r1, c0, c1 = min(lignes), max(lignes)+1, min(colonnes), max(colonnes)+1
        y0, y1 = max(0, (r0-1)*CASE22), min(HAUTEUR22, (r1+1)*CASE22)
        x0, x1 = max(0, (c0-1)*CASE22), min(LARGEUR22, (c1+1)*CASE22)
        change = pixels[y0:y1, x0:x1]
        ys, xs = np.nonzero(change)
        tache = {"x": (x0+xs.mean()+.5)/LARGEUR22, "y": (y0+ys.mean()+.5)/HAUTEUR22, "dx": 0., "dy": 0.,
                 "l": (c1-c0)*CASE22/LARGEUR22, "h": (r1-r0)*CASE22/HAUTEUR22, "aire": len(groupe), "genre": "place",
                 "groupe": groupe}
        autour = ~change
        if autour.sum() < 8:
            return tache
        fond = np.median(petit[y0:y1, x0:x1][autour], axis=0)
        ici = np.abs(petit[y0:y1, x0:x1][change]-fond).max(1).astype(np.float32)
        hier = np.abs(avant[y0:y1, x0:x1][change]-fond).max(1).astype(np.float32)
        poids_ici, poids_hier = float(ici.sum()), float(hier.sum())
        if poids_ici < 1. and poids_hier < 1.:
            return tache
        if poids_ici >= 1.:
            ax, ay = float((xs*ici).sum()/poids_ici), float((ys*ici).sum()/poids_ici)
            tache["x"], tache["y"] = (x0+ax+.5)/LARGEUR22, (y0+ay+.5)/HAUTEUR22
        if poids_hier < ABSENT22*poids_ici:
            tache["genre"] = "venu"
            return tache
        bx, by = float((xs*hier).sum()/poids_hier), float((ys*hier).sum()/poids_hier)
        if poids_ici < ABSENT22*poids_hier:
            tache.update(x=(x0+bx+.5)/LARGEUR22, y=(y0+by+.5)/HAUTEUR22, genre="parti")
            return tache
        dx, dy = (ax-bx)/LARGEUR22, (ay-by)/HAUTEUR22
        if math.hypot(dx, dy) >= SUR_PLACE22:
            tache.update(dx=dx, dy=dy, genre="mobile")
        return tache


def touches_intervalle22(programme, debut, fin):
    """Dominant keys in a capture interval, even when a tap has already been released."""
    poids = Counter()
    pointeur = False
    for etape in programme:
        duree = min(fin, etape["end_frame"])-max(debut, etape["start_frame"])
        if duree <= 0:
            continue
        touches = tuple(sorted(etape.get("keys", ())))
        if touches:
            poids[touches] += duree
        pointeur |= bool(etape.get("buttons"))
    return poids.most_common(1)[0][0] if poids else None if pointeur else ()


def _moyenne22(pas):
    """Mean move of a list of steps and their spread around it."""
    mx, my = sum(p[0] for p in pas)/len(pas), sum(p[1] for p in pas)/len(pas)
    return mx, my, sum((p[0]-mx)**2+(p[1]-my)**2 for p in pas)/len(pas)


def direction22(dx, dy):
    """The name of a move on the screen (y grows downward)."""
    return DIRECTIONS22[round(math.atan2(dy, dx)/(math.pi/4)) % 8]


class Suivi22:
    """Tracks of the moving patches and, among them, the one our keys move. A key is credited with a move only
    against what the same track does without it: a thing that drifts the same way whatever is held is not ours."""

    def __init__(self):
        self.pistes, self.avatar, self.dernier_t = [], None, None
        self.effets = {}                  # key -> [steps it moved the avatar, made something new, was held, on a still screen]
        self.fond = [0, 0]                # steps something new came, steps, with no key held or several

    def voir(self, scene, touches, t):
        """`touches`: the keys held, alone, over the interval this scene closes; () when none was; None when the
        interval mixed several inputs and nothing can be credited."""
        dt = .2 if self.dernier_t is None else min(1., max(.05, t-self.dernier_t))
        self.dernier_t = t
        cle = None if touches is None or scene.camera else tuple(touches)
        vues = set()
        if not scene.camera:
            for tache in scene.taches:
                if tache["genre"] != "mobile":
                    continue
                depart = (tache["x"]-tache["dx"], tache["y"]-tache["dy"])
                piste = self._proche(depart, RAYON22, vues) or self._proche((tache["x"], tache["y"]), RAYON22/2, vues)
                if piste is None:
                    piste = {"x": 0., "y": 0., "vx": 0., "vy": 0., "l": 0., "h": 0., "t": t, "pas": {}}
                    self.pistes.append(piste)
                vues.add(id(piste))
                piste.update(x=tache["x"], y=tache["y"], l=tache["l"], h=tache["h"], t=t,
                             vx=.5*piste["vx"]+.5*tache["dx"]/dt, vy=.5*piste["vy"]+.5*tache["dy"]/dt)
                if cle is not None:
                    piste["pas"][cle] = (piste["pas"].get(cle, [])+[(tache["dx"], tache["dy"])])[-ECHANTILLONS22:]
        for piste in self.pistes:
            if id(piste) not in vues:
                piste["vx"] = piste["vy"] = 0.
                if cle is not None and t-piste["t"] <= REPOS22:       # it stood still under these keys
                    piste["pas"][cle] = (piste["pas"].get(cle, [])+[(0., 0.)])[-ECHANTILLONS22:]
        self.pistes = sorted((p for p in self.pistes if t-p["t"] <= DORMANCE22), key=lambda p: p["t"])[-PISTES22:]
        self.avatar = max(self.pistes, key=self._pilote, default=None)
        if self.avatar is not None and self._pilote(self.avatar) <= 0:
            self.avatar = None
        if cle is not None:
            mu = self.avatar is not None and id(self.avatar) in vues
            neuf = scene.compteur or any(x.get("neuf") for x in scene.taches) or (
                scene.bouge and not any(x["genre"] == "mobile" for x in scene.taches))
            if len(cle) == 1:
                effet = self.effets.setdefault(cle[0], [0, 0, 0, 0])
                effet[0] += mu
                effet[1] += neuf and not mu
                effet[2] += 1
                effet[3] += not scene.bouge
            else:
                self.fond[0] += neuf
                self.fond[1] += 1

    def ecran(self):
        """The screen is another one: a key seen to do nothing did so on the screen left behind (a menu, a
        pause), and must be seen again here before anything is said of it."""
        self.effets = {touche: effet for touche, effet in self.effets.items() if effet[0] or effet[1]}

    def _proche(self, point, rayon, prises):
        libres = [p for p in self.pistes if id(p) not in prises]
        piste = min(libres, key=lambda p: math.hypot(p["x"]-point[0], p["y"]-point[1]), default=None)
        if piste is not None and math.hypot(piste["x"]-point[0], piste["y"]-point[1]) <= rayon:
            return piste
        return None

    @staticmethod
    def _sens(piste):
        """key -> (unit move, steps seen) for the keys under which this track moves otherwise than without them."""
        sens = {}
        for cle, sous in piste["pas"].items():
            hors = [pas for autre, liste in piste["pas"].items() if autre != cle for pas in liste]
            if len(cle) != 1 or len(sous) < VUES22 or len(hors) < VUES22:
                continue
            (ax, ay, va), (bx, by, vb) = _moyenne22(sous), _moyenne22(hors)
            ex, ey = ax-bx, ay-by
            effet = math.hypot(ex, ey)
            if effet >= EFFET22 and effet >= NET22*(math.sqrt(va/len(sous)+vb/len(hors))+1e-4):
                sens[cle[0]] = (ex/effet, ey/effet, len(sous))
        return sens

    def _pilote(self, piste):
        """How much this track is the thing we steer: the steps seen of the keys that move it."""
        return sum(n for _, _, n in self._sens(piste).values())

    def controles(self):
        """What each key was seen to do: 'ArrowRight->right, Space->up, x->acts, e->nothing'. A key is said to
        act when something new comes with it more than without, and to do nothing only on a still screen."""
        sens = self._sens(self.avatar) if self.avatar is not None else {}
        parties = [f"{touche}->{direction22(dx, dy)}" for touche, (dx, dy, _) in sens.items()]
        for touche, (mu, neuf, n, calme) in self.effets.items():
            if touche in sens or n < VUES22:
                continue
            ailleurs = [self.fond[0]+sum(e[1] for k, e in self.effets.items() if k != touche),
                        self.fond[1]+sum(e[2] for k, e in self.effets.items() if k != touche)]
            if neuf >= .6*n and ailleurs[1] >= 3 and neuf/n >= 2*ailleurs[0]/ailleurs[1]+.2:
                parties.append(f"{touche}->acts")
            elif not mu and not neuf and calme >= .8*n:
                parties.append(f"{touche}->nothing")
        return ", ".join(parties[:10])

    def mobiles(self, t):
        """The things that moved on their own at this step, the fastest first."""
        return sorted((p for p in self.pistes if p is not self.avatar and p["t"] == t
                       and math.hypot(p["vx"], p["vy"]) >= MOBILE22),
                      key=lambda p: -math.hypot(p["vx"], p["vy"]))

    def autonomes(self, t, mouvement_attribue):
        """Keep known ambient motion even during input, without labeling an untracked pawn autonomous."""
        mobiles = self.mobiles(t)
        if mouvement_attribue and len(mobiles) == 1:
            repos = mobiles[0].get("pas", {}).get((), ())
            if not any(math.hypot(*pas) >= EFFET22 for pas in repos):
                return []
        return mobiles

    def contact(self, t):
        """Seconds before the nearest thing on its way to the avatar reaches it; None when nothing comes."""
        if self.avatar is None:
            return None
        delais = []
        for p in self.mobiles(t):
            rx, ry = self.avatar["x"]-p["x"], self.avatar["y"]-p["y"]
            distance, vitesse = math.hypot(rx, ry), math.hypot(p["vx"], p["vy"])
            approche = (p["vx"]*rx+p["vy"]*ry)/max(distance, 1e-6)
            if approche > 0 and abs(rx*p["vy"]-ry*p["vx"])/vitesse < FROLE22:
                delais.append(distance/approche)
        return min(delais, default=None)


# ---- what the model is shown ----

def souris22(controles):
    return bool(re.search(r"\b(?:mouse|souris|click(?:s|ing)?|cursor|aim(?:ing)?|drag(?:ging)?|pointer|hover)\b",
                          controles or "", re.I))


def quadriller22(image, *, discret=False):
    """The 0-999 grid: faint lines every 100 units labelled on the top and left edges, and in the middle of the
    picture small crosses every 50, so that a target between two lines can still be placed."""
    return Image.alpha_composite(image.convert("RGBA"), _grille22(image.size, discret)).convert("RGB")


@lru_cache(maxsize=12)
def _grille22(taille, discret):
    l, h = taille
    calque = Image.new("RGBA", taille)
    d = ImageDraw.Draw(calque)
    corps = max(10, min(l, h)//45)
    try:
        police = ImageFont.load_default(size=corps)
    except (TypeError, OSError):
        police = ImageFont.load_default()
    for v in range(100, 1000, 100):
        x, y = round(v*(l-1)/999), round(v*(h-1)/999)
        if discret:
            for a,b in (((x,0),(x,5)),((x,h-6),(x,h-1)),((0,y),(5,y)),((l-6,y),(l-1,y))):
                d.line([a,b], fill=(255,255,255,150), width=1)
        else:
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 40), width=1)
            d.line([(0, y), (l, y)], fill=(255, 0, 255, 40), width=1)
        for tx, ty in ((x+2, 1), (1, y+1)):
            d.rectangle([tx-1, ty-1, tx+3*corps*.62, ty+corps+1], fill=(0, 0, 0, 120))
            d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=police)
    for vx in range(250, 800, 100):
        for vy in range(250, 800, 100):
            x, y = round(vx*(l-1)/999), round(vy*(h-1)/999)
            if discret:
                d.point((x,y), fill=(255,255,255,28))
            else:
                d.line([(x-3, y), (x+3, y)], fill=(255, 0, 255, 70), width=1)
                d.line([(x, y-3), (x, y+3)], fill=(255, 0, 255, 70), width=1)
    return calque


def marquer22(vue, boite, taille, suivi, scene, t):
    """Marks of the last moves on the picture the actor gets, around things and never over them: a cyan frame on
    what the keys move, an amber frame and arrow on what moves on its own, a green line under a counter that
    changed. `boite` is the part of the frame the picture shows (frame pixels), `taille` the frame's size."""
    x0, y0, x1, y1 = boite or (0, 0, *taille)
    kx, ky = vue.size[0]/max(1, x1-x0), vue.size[1]/max(1, y1-y0)

    def point(x, y):
        return (x*taille[0]-x0)*kx, (y*taille[1]-y0)*ky

    def cadre(p, marge):
        cx, cy = point(p["x"], p["y"])
        dl, dh = max(6., p["l"]*taille[0]*kx/2)+marge, max(6., p["h"]*taille[1]*ky/2)+marge
        return [cx-dl, cy-dh, cx+dl, cy+dh]

    fond = vue.convert("RGBA")
    calque = Image.new("RGBA", fond.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(calque)
    dessine = False
    for p in suivi.mobiles(t)[:MARQUES22]:
        cx, cy = point(p["x"], p["y"])
        vx, vy = p["vx"]*taille[0]*kx*.5, p["vy"]*taille[1]*ky*.5          # where it will be in half a second
        longueur = math.hypot(vx, vy)
        if longueur < 1.:
            continue
        k = min(120., max(16., longueur))/longueur
        bx, by = cx+vx*k, cy+vy*k
        d.rectangle(cadre(p, 3), outline=(255, 176, 0, 200), width=1)
        d.line([(cx, cy), (bx, by)], fill=(255, 176, 0, 230), width=2)
        ux, uy = vx/longueur, vy/longueur
        d.polygon([(bx, by), (bx-7*ux-4*uy, by-7*uy+4*ux), (bx-7*ux+4*uy, by-7*uy-4*ux)], fill=(255, 176, 0, 230))
        dessine = True
    if suivi.avatar is not None and t-suivi.avatar["t"] <= 3.:
        d.rectangle(cadre(suivi.avatar, 5), outline=(0, 230, 255, 230), width=2)
        dessine = True
    for tache in scene.taches:
        if tache["genre"] == "compteur":
            cx, cy = point(tache["x"], tache["y"])
            dl, dh = max(8., tache["l"]*taille[0]*kx/2), max(5., tache["h"]*taille[1]*ky/2)
            d.line([(cx-dl, cy+dh+2), (cx+dl, cy+dh+2)], fill=(60, 255, 90, 230), width=2)
            dessine = True
    return Image.alpha_composite(fond, calque).convert("RGB") if dessine else vue


def viseur22(vue, cible):
    """Mark a pointer target with four thin arms and leave its centre visible."""
    image = vue.copy()
    d = ImageDraw.Draw(image)
    x,y = (round(v*(cote-1)/999) for v,cote in zip(cible,image.size))
    traits = [((x-6,y),(x-3,y)), ((x+3,y),(x+6,y)),
              ((x,y-6),(x,y-3)), ((x,y+3),(x,y+6))]
    for trait in traits:
        d.line(trait,fill=(16,16,16),width=3)
        d.line(trait,fill=(255,255,255),width=1)
    return image
