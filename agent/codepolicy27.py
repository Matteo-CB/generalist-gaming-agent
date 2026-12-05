"""Phase 27: a controller written by the coach plays between the coach's replies.

In a fast game a reply every few seconds reacts too late. The coach may write `def control(s)`: a few lines of
Python that are called at every decision point on what the pixels show now, and that return one line of the
command language. The model thinks off line; its code acts in real time.

What the code is given is computed here, by trusted code: the coloured things of the game area (their place,
size, colour, speed, whether they ever moved), and the player once its motion has been seen to follow the
movement keys. The code itself never runs in the agent's process: it goes to a separate interpreter with a
memory limit, is checked node by node before it leaves, counts its own lines, and is killed with its
interpreter when it overstays. Before it may act it is tested on ten seconds of states: the last five seconds
seen, replayed, then five seconds of play it shadows without acting. It must answer every call, fast, with
commands that parse. A new version never interrupts the one that plays: it is tested beside it. While a
controller plays, a guard hands the game back to the model at once on a scene break, a refused input, a menu,
a frozen screen or an error. Nothing here knows a game.
"""
from __future__ import annotations

import ast
import json
import math
import queue
import re
import subprocess
import sys
import threading
from collections import Counter, deque
from time import perf_counter

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:                                            # the plain numpy path below is then used
    cv2 = None

VUE27 = 192                      # long side (pixels) of the controller's view of the game area
FOND27 = .12                     # a colour covering more of the view than this is background
COULEURS27 = 10                  # colours looked at, the most frequent first
CHOSE_MIN27 = 3                  # pixels of the smallest thing kept
CHOSES27 = 40                    # things kept per view, the largest first
SUIVI_R27 = 120.                 # largest move (0-999 grid) between two views that is still the same thing
FIXE_S27 = 5.                    # a thing that has not moved for this long is static: text, walls, labels
MOI_N27 = 10                     # observations of a thing under movement keys before it can be the player
MOI_TOUCHES27 = 3                # over which the keys changed at least this many times
MOI_R27 = .75                    # correlation of its motion with the keys
SOURCE_MAX27 = 3000              # characters of a controller, at most
LIGNES_MAX27 = 20000             # lines one call may execute
APPEL_MAX_S27 = .12              # a call slower than this kills the interpreter
CIBLE_MS27 = 5.                  # what a call should take; reported, with the share of calls that kept it
LENT_MS27 = 25.                  # nine calls in ten of a controller under test answer within this (an eighth of
                                 # the time between two decisions). Measured on a loaded machine, the round trip
                                 # to the interpreter alone took 8 ms nine times in ten: 5 ms would drop good code
REJEU27 = 25                     # states kept for the replay of a new controller (five seconds of play)
OMBRE_VIF_S27 = 5.               # seconds a new controller then shadows play before it may act
OMBRE_S27 = REJEU27*.2+OMBRE_VIF_S27     # ten seconds of states in all. The coach revises its code every six
                                 # or seven seconds: a test longer than that never ends (measured: with ten
                                 # seconds of live shadow, four versions in a row never played)
ERREURS_MAX27 = 3                # failing calls in a row before the controller is dropped
VIE_S27 = 75.                    # a controller plays this long at most without the coach renewing it
IMMOBILE27 = 8                   # calls without a changed pixel before the game is handed back
RENVOI_S27 = 1.                  # an unchanged command is sent again after this long (an open hold ends)
TRACE27 = 30                     # recent calls summarised for the coach
MEMOIRE_MO27 = 384

CONSIGNE27 = """
Fast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): your replies come every few seconds and the player's every half second, too slow to react. There, write CODE: a Python controller that is called at every decision point (every 0.2 s) between your replies and plays from what the pixels show. control(s) returns one line of commands (as above, 0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state at every call: keys, pointer and fire together (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).
  s.me -> the player once its motion has followed your movement keys (THINGS says so), else None (often): then find it by colour
  s.find((r, g, b), tol=40) -> the things of that colour, largest first; each has x, y (centre), w, h (size), n (pixels), rgb, vx, vy (speed per second, 0-999 grid), static (never moved for 5 s: text, labels, walls)
  s.moving() -> the things that are moving;  s.nearest(things, x, y) -> the closest one or None
  s.dist(a, b) -> distance between two things or (x, y) points;  s.mem -> a dict kept between calls;  s.t -> seconds running;  math
  s.log -> the last facts of this game's journal, oldest first, as [seconds, kind, text, value] rows (kind 'S': a score read, 'E': a run ended or a life lost, 'N': your note after a failure)
Use s.me when THINGS names the player, else its colour; when you cannot find it, fire or keep still rather than hold one direction (that pins it in a corner). Skip static things when looking for enemies or targets. Take colours from THINGS (approximate: tol 30-60). No imports, no while loops; keep it short. CONTROLLER shows what the recent calls found and sent: fix a colour that finds nothing or the wrong things. Example (aim at the nearest red enemy and fire, keep away from it):
def control(s):
    p = s.me or s.nearest(s.find((240, 240, 240)), 500, 500)
    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static]
    if not p or not foes:
        return 'hold Mouse 500 500'
    f = s.nearest(foes, p.x, p.y)
    away = 'a' if f.x > p.x else 'd'
    return f'hold {away}+Mouse {f.x} {f.y}'
Plain Python only: no imports, no while, no lambda, no classes, no type(), no try; a version that uses them is refused and CONTROLLER tells you why. A new version is tested before it acts (replayed on the last five seconds, then five seconds beside the play) while the one already running keeps playing; every new version starts that test again, so say CODE: keep unless the code must change (keep also resumes a controller paused by a menu or a new screen). CODE: none stops it. Menus, puzzles that need thought, idle / clicker and management games: CODE: none.
"""
CHAMP_CODE27 = "\nCODE: none, keep, or a controller in a ```python block (fast real-time games only)"
_BLOC27 = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_CODE27 = re.compile(r"^\s*\**\s*CODE\s*\**\s*:\s*\**\s*(.*)$", re.I | re.M)
_INTERDITS27 = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try,
                ast.Raise, ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.Yield, ast.YieldFrom,
                ast.Delete, ast.Lambda)
_NOMS27 = frozenset(("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min",
                     "range", "reversed", "round", "set", "sorted", "sum", "tuple", "zip", "str", "True", "False",
                     "None", "math"))
_ATTRIBUTS27 = frozenset(("me", "find", "moving", "nearest", "dist", "mem", "t", "log", "x", "y", "w", "h", "n", "rgb", "vx",
                          "vy", "static", "get", "append", "items", "keys", "values", "setdefault", "pop", "sqrt",
                          "hypot", "atan2", "cos", "sin", "pi", "floor", "ceil", "copysign", "degrees", "radians",
                          "fabs", "exp", "log", "inf", "sort", "index", "count", "update", "extend", "insert",
                          "join", "format", "lower", "upper", "strip", "split", "startswith", "endswith"))
_DIRECTIONS27 = {"a": (-1, 0), "arrowleft": (-1, 0), "d": (1, 0), "arrowright": (1, 0), "w": (0, -1),
                 "arrowup": (0, -1), "s": (0, 1), "arrowdown": (0, 1)}


def source27(texte):
    """What a coach reply says about the controller: 'none', 'keep', the source of a new one, or None when
    the reply has no CODE field."""
    champ = _CODE27.search(texte or "")
    if champ is None:
        return None
    bloc = _BLOC27.search(texte[champ.start():])
    if bloc:
        return bloc.group(1).strip()
    mot = champ.group(1).strip().lower().strip("`. ")
    if mot.startswith("def control"):                        # a controller written without its fence
        return texte[champ.start():].split(":", 1)[1].strip()
    return "keep" if mot.startswith("keep") else "none"


def valider27(source):
    """Raise ValueError unless `source` is a short module of plain functions with `control(s)` among them."""
    lignes = [l for l in source.splitlines() if l.strip() and not l.strip().startswith("#")
              and not re.fullmatch(r"\s*import\s+math\s*", l)]
    source = "\n".join(lignes)
    if not source or len(source) > SOURCE_MAX27:
        raise ValueError("controller empty or too long")
    try:
        arbre = ast.parse(source)
    except SyntaxError as erreur:
        raise ValueError(f"syntax error line {erreur.lineno}: {erreur.msg}") from None
    definis = set()
    for noeud in ast.walk(arbre):
        if isinstance(noeud, ast.Name) and isinstance(noeud.ctx, ast.Store):
            definis.add(noeud.id)
        elif isinstance(noeud, ast.FunctionDef):
            definis.add(noeud.name)
        elif isinstance(noeud, ast.arg):
            definis.add(noeud.arg)
    for noeud in ast.walk(arbre):
        if isinstance(noeud, _INTERDITS27):
            raise ValueError(f"not allowed: {type(noeud).__name__}")
        if isinstance(noeud, ast.Attribute) and noeud.attr not in _ATTRIBUTS27:
            raise ValueError(f"unknown attribute: {noeud.attr}")
        if isinstance(noeud, ast.Name) and noeud.id not in _NOMS27 and noeud.id not in definis:
            raise ValueError(f"unknown name: {noeud.id}")
        if isinstance(noeud, ast.Constant) and isinstance(noeud.value, str) and "__" in noeud.value:
            raise ValueError("forbidden text")
    corps = [n for n in arbre.body if not isinstance(n, ast.FunctionDef)]
    if corps or not any(isinstance(n, ast.FunctionDef) and n.name == "control" and len(n.args.args) == 1
                        for n in arbre.body):
        raise ValueError("define only functions, with def control(s) among them")
    return source


# ---- the interpreter apart ----

ENFANT27 = r'''
import json, math, sys
try:
    import resource
    limite = int(sys.argv[1])*1024*1024
    resource.setrlimit(resource.RLIMIT_AS, (limite, limite))
    print(json.dumps({"pret": True, "rlimit": limite}), flush=True)
except Exception as erreur:
    print(json.dumps({"pret": True, "rlimit": None, "raison": type(erreur).__name__}), flush=True)

class Chose:
    __slots__ = ("x", "y", "w", "h", "n", "rgb", "vx", "vy", "static")
    def __init__(self, d):
        self.x, self.y, self.w, self.h, self.n = d[0], d[1], d[2], d[3], d[4]
        self.rgb, self.vx, self.vy, self.static = (d[5], d[6], d[7]), d[8], d[9], bool(d[10])
    def __repr__(self):
        return "thing(%d,%d %dx%d rgb%s)" % (self.x, self.y, self.w, self.h, self.rgb)

class Etat:
    def __init__(self, etat, mem, trace):
        self._choses = [Chose(d) for d in etat["choses"]]
        self.me = self._choses[etat["moi"]] if etat.get("moi") is not None else None
        self.mem, self.t, self._trace, self.log = mem, etat["t"], trace, etat.get("journal") or []
    def find(self, rgb, tol=40):
        r, g, b = rgb
        trouve = [c for c in self._choses if max(abs(c.rgb[0]-r), abs(c.rgb[1]-g), abs(c.rgb[2]-b)) <= tol]
        self._trace.append(["find", [int(r), int(g), int(b)], len(trouve)])
        return trouve
    def moving(self):
        trouve = [c for c in self._choses if not c.static and (abs(c.vx)+abs(c.vy)) >= 10]
        self._trace.append(["moving", None, len(trouve)])
        return trouve
    @staticmethod
    def _xy(a):
        return (a.x, a.y) if hasattr(a, "x") else (a[0], a[1])
    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax-bx, ay-by)
    def nearest(self, choses, x, y=None):
        if y is None:
            x, y = self._xy(x)
        choses = list(choses)
        return min(choses, key=lambda c: (c.x-x)**2+(c.y-y)**2) if choses else None

class Budget(Exception):
    pass

SURS = {k: __builtins__.__dict__[k] if hasattr(__builtins__, "__dict__") else __builtins__[k] for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range",
    "reversed", "round", "set", "sorted", "sum", "tuple", "zip", "str")}
controles, memoires = {"joue": None, "essai": None}, {"joue": {}, "essai": {}}
for ligne in sys.stdin:
    try:
        demande = json.loads(ligne)
        place = "essai" if demande.get("place") == "essai" else "joue"
        if "code" in demande:
            espace = {"__builtins__": SURS, "math": math}
            exec(compile(demande["code"], "<controller>", "exec"), espace)
            controles[place], memoires[place] = espace["control"], {}
            print(json.dumps({"ok": True}), flush=True)
            continue
        if demande.get("promouvoir"):
            if controles["essai"] is None:
                raise RuntimeError("no controller under test")
            controles["joue"], memoires["joue"] = controles["essai"], {}
            controles["essai"], memoires["essai"] = None, {}
            print(json.dumps({"ok": True}), flush=True)
            continue
        controle, memoire = controles[place], memoires[place]
        if controle is None:
            raise RuntimeError("no controller loaded")
        trace, compte = [], [0]
        def traceur(cadre, evenement, argument):
            if evenement == "line":
                compte[0] += 1
                if compte[0] > demande["lignes"]:
                    raise Budget("too many lines")
            return traceur
        mem = dict(memoire) if demande.get("essai") else memoire
        sys.settrace(traceur)
        try:
            sortie = controle(Etat(demande["etat"], mem, trace))
        finally:
            sys.settrace(None)
        if sortie is not None and not isinstance(sortie, str):
            raise TypeError("control must return a line of commands")
        print(json.dumps({"ok": True, "cmd": sortie or "", "trace": trace[:6]}), flush=True)
    except MemoryError:
        print(json.dumps({"ok": False, "erreur": "MemoryError"}), flush=True)
    except Exception as erreur:
        print(json.dumps({"ok": False, "erreur": type(erreur).__name__+": "+str(erreur)[:120]}), flush=True)
'''


class Bac27:
    """One separate interpreter for the session: fresh, address space capped where the system allows it,
    killed and started again when a call overstays."""

    def __init__(self, memoire_mo=MEMOIRE_MO27, delai=APPEL_MAX_S27):
        self.memoire_mo, self.delai = memoire_mo, delai
        self.proc, self.sorties, self.rlimit = None, None, None
        self.compte = Counter()
        self.verrou = threading.Lock()

    def _lire(self, proc, sorties):
        for ligne in proc.stdout:
            sorties.put(ligne)
        sorties.put(None)

    def demarrer(self, attente=6.):
        self.fermer()
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", ENFANT27, str(self.memoire_mo)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", bufsize=1)
        self.sorties = queue.Queue()
        threading.Thread(target=self._lire, args=(self.proc, self.sorties), daemon=True).start()
        self.compte["demarrages"] += 1
        try:
            pret = json.loads(self.sorties.get(timeout=attente) or "{}")
            self.rlimit = pret.get("rlimit")
            return bool(pret.get("pret"))
        except (queue.Empty, ValueError):
            self.fermer()
            return False

    def vivant(self):
        return self.proc is not None and self.proc.poll() is None

    def echanger(self, demande, delai=None):
        """(True, reply) or (False, reason). A call that overstays kills the interpreter."""
        with self.verrou:
            if not self.vivant() and not self.demarrer():
                return False, "sandbox unavailable"
            try:
                self.proc.stdin.write(json.dumps(demande)+"\n")
                self.proc.stdin.flush()
                ligne = self.sorties.get(timeout=delai or self.delai)
            except queue.Empty:
                self.compte["tues"] += 1
                self.fermer()
                return False, "timeout"
            except (OSError, ValueError):
                self.fermer()
                return False, "sandbox died"
            if ligne is None:
                self.compte["morts"] += 1
                self.fermer()
                return False, "sandbox died"
            reponse = json.loads(ligne)
            self.compte["appels"] += 1
            return (True, reponse) if reponse.get("ok") else (False, reponse.get("erreur", "error"))

    def fermer(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=2.)
            except Exception:
                pass
            for flux in (proc.stdin, proc.stdout):
                try:
                    flux.close()
                except Exception:
                    pass


# ---- what the pixels show: things, their speed, the player ----

def vue27(image, boite=None):
    """The game area as a small RGB array: what a controller's state is read from."""
    vue = image.crop(boite) if boite else image
    l, h = vue.size
    k = VUE27/max(l, h)
    # nearest neighbour: a thing keeps its own colour to its edge, where a smooth filter would invent others
    return np.asarray(vue.convert("RGB").resize((max(8, round(l*k)), max(8, round(h*k))), Image.NEAREST), dtype=np.uint8)


def _composantes27(masque):
    """(x0, y0, x1, y1, pixels, sum x, sum y) of each 8-connected component of a boolean mask."""
    if cv2 is not None:
        n, _, stats, centres = cv2.connectedComponentsWithStats(masque.astype(np.uint8), 8, cv2.CV_32S)
        return [(int(s[0]), int(s[1]), int(s[0]+s[2]), int(s[1]+s[3]), int(s[4]), float(c[0])*s[4], float(c[1])*s[4])
                for s, c in zip(stats[1:n], centres[1:n])]
    vus, sorties = np.zeros(masque.shape, bool), []
    h, l = masque.shape
    for y, x in zip(*np.nonzero(masque)):
        if vus[y, x]:
            continue
        pile, x0, y0, x1, y1, n, sx, sy = [(int(y), int(x))], l, h, 0, 0, 0, 0., 0.
        vus[y, x] = True
        while pile:
            r, c = pile.pop()
            x0, y0, x1, y1, n, sx, sy = min(x0, c), min(y0, r), max(x1, c+1), max(y1, r+1), n+1, sx+c, sy+r
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    v, w = r+dr, c+dc
                    if 0 <= v < h and 0 <= w < l and masque[v, w] and not vus[v, w]:
                        vus[v, w] = True
                        pile.append((v, w))
        sorties.append((x0, y0, x1, y1, n, sx, sy))
    return sorties


def choses27(vue):
    """The coloured things of a view: one per connected patch of a colour that is not background. Each is
    [x, y, w, h, pixels, r, g, b] with x, y, w, h on the 0-999 grid."""
    h, l = vue.shape[:2]
    codes = (vue[..., 0].astype(np.uint16) >> 4 << 8) | (vue[..., 1].astype(np.uint16) >> 4 << 4) | (vue[..., 2] >> 4)
    compte = np.bincount(codes.ravel(), minlength=4096)
    ordre = np.argsort(compte)[::-1]
    sx, sy = 999./max(1, l-1), 999./max(1, h-1)
    sorties = []
    for code in ordre[:COULEURS27+8]:
        if compte[code] < CHOSE_MIN27:
            break
        if compte[code] >= FOND27*codes.size:
            continue
        masque = codes == code
        couleur = vue[masque].mean(axis=0)
        for x0, y0, x1, y1, n, somme_x, somme_y in _composantes27(masque):
            if n >= CHOSE_MIN27:
                sorties.append([round(somme_x/n*sx), round(somme_y/n*sy), max(1, round((x1-x0)*sx)),
                                max(1, round((y1-y0)*sy)), n, int(couleur[0]), int(couleur[1]), int(couleur[2])])
        if len(sorties) >= 4*CHOSES27:
            break
    sorties.sort(key=lambda c: -c[4])
    return sorties[:CHOSES27]


def direction27(commande):
    """The direction (dx, dy) the movement keys of a command line push toward, (0, 0) without any."""
    dx = dy = 0
    for mot in re.split(r"[\s+;]+", (commande or "").lower()):
        if mot in _DIRECTIONS27:
            dx, dy = dx+_DIRECTIONS27[mot][0], dy+_DIRECTIONS27[mot][1]
    return (max(-1, min(1, dx)), max(-1, min(1, dy)))


class Suivi27:
    """Things followed from view to view: which is which, how fast it goes, whether it ever moved, and which
    one follows the movement keys (the player)."""

    def __init__(self):
        self.pistes, self.suivant, self.t = [], 1, None
        self.moi = None
        self.historique = deque(maxlen=REJEU27)              # (t, state) of the last views
        self.touches_vues = 0

    def voir(self, vue, t, commande=None, rupture=False):
        choses = choses27(vue)
        dt = None if self.t is None else t-self.t
        if rupture or dt is None or dt <= 0 or dt > 1.:
            self.pistes, self.moi = [], None                 # another scene: nothing carries over
        direction = direction27(commande)
        libres, nouvelles = list(self.pistes), []
        for c in choses:
            proche, ecart = None, SUIVI_R27
            for p in libres:
                if max(abs(p["rgb"][k]-c[5+k]) for k in range(3)) > 48 or not .4 <= (p["n"]+1.)/(c[4]+1.) <= 2.5:
                    continue
                d = math.hypot(p["x"]-c[0], p["y"]-c[1])
                if d < ecart:
                    proche, ecart = p, d
            if proche is None:
                piste = {"id": self.suivant, "x": c[0], "y": c[1], "w": c[2], "h": c[3], "n": c[4], "rgb": c[5:8],
                         "vx": 0., "vy": 0., "bouge_t": None, "ne_t": t, "accord": deque(maxlen=40), "sens": set()}
                self.suivant += 1
            else:
                libres.remove(proche)
                piste = proche
                vx, vy = (c[0]-piste["x"])/dt, (c[1]-piste["y"])/dt
                piste["vx"], piste["vy"] = .5*piste["vx"]+.5*vx, .5*piste["vy"]+.5*vy
                if abs(c[0]-piste["x"])+abs(c[1]-piste["y"]) >= 4:
                    piste["bouge_t"] = t
                if direction != (0, 0):                      # does it go where the keys push?
                    norme = math.hypot(vx, vy)
                    piste["accord"].append((vx*direction[0]+vy*direction[1])/norme/math.hypot(*direction)
                                           if norme >= 8. else 0.)
                    piste["sens"].add(direction)
                piste.update(x=c[0], y=c[1], w=c[2], h=c[3], n=c[4], rgb=c[5:8])
            nouvelles.append(piste)
        self.pistes, self.t = nouvelles, t
        self.moi = self._joueur()
        etat = self.etat(t)
        self.historique.append((t, etat))
        return etat

    def _joueur(self):
        meilleur, score = None, MOI_R27
        for p in self.pistes:
            if len(p["accord"]) >= MOI_N27 and len(p["sens"]) >= min(MOI_TOUCHES27, 2):
                accord = float(np.mean(p["accord"]))
                if accord >= score:
                    meilleur, score = p["id"], accord
        return meilleur

    def fixe(self, piste, t):
        depuis = piste["bouge_t"] if piste["bouge_t"] is not None else piste["ne_t"]
        return t-depuis >= FIXE_S27 and (piste["bouge_t"] is None or t-piste["bouge_t"] >= FIXE_S27)

    def etat(self, t):
        """Plain data for the controller: every thing as a flat row, and which row is the player."""
        lignes, moi = [], None
        for k, p in enumerate(self.pistes):
            if p["id"] == self.moi:
                moi = k
            lignes.append([p["x"], p["y"], p["w"], p["h"], p["n"], *p["rgb"], round(p["vx"], 1), round(p["vy"], 1),
                           int(self.fixe(p, t))])
        return {"choses": lignes, "moi": moi, "t": 0.}

    def decrire(self, t, n=9):
        """THINGS: what a controller can look for, in words the coach can copy colours from."""
        if not self.pistes:
            return "THINGS: nothing but background is seen in the game area."
        groupes = {}
        for p in self.pistes:
            cle = tuple(v >> 5 for v in p["rgb"])
            g = groupes.setdefault(cle, {"rgb": p["rgb"], "n": 0, "mobiles": 0, "fixes": 0, "moi": False, "aire": 0})
            g["n"] += 1
            g["aire"] += p["n"]
            g["mobiles"] += int(abs(p["vx"])+abs(p["vy"]) >= 10)
            g["fixes"] += int(self.fixe(p, t))
            g["moi"] |= p["id"] == self.moi
        lignes = []
        for g in sorted(groupes.values(), key=lambda g: -g["aire"])[:n]:
            quoi = "THE PLAYER (its motion follows your keys)" if g["moi"] else (
                "static" if g["fixes"] == g["n"] else f"{g['mobiles']} moving" if g["mobiles"] else "still")
            lignes.append(f"  rgb{tuple(g['rgb'])}: {g['n']} thing(s), {quoi}")
        return "THINGS in the game area (colour: how many, what they do):\n"+"\n".join(lignes)


# ---- the controller's life: replay, shadow, play, hand back ----

class Pilotage27:
    """The life of the coach's controllers. One plays; a newer one may be under test beside it. A new version
    never interrupts the one that plays: it is replayed on the last states seen, then shadows play for a few
    seconds, and only then takes its place."""

    def __init__(self, bac=None):
        self.bac = bac or Bac27()
        self.suivi = Suivi27()
        self.source, self.joue, self.depuis = None, False, 0.         # the controller that plays, or is paused
        self.renouvele_t, self.pause = 0., ""
        self.essai = None                                    # the version under test: source, start, calls
        self.erreurs, self.immobile, self.appels = 0, 0, 0
        self.derniere, self.derniere_t = None, -1e9
        self.durees_ms, self.trace = [], deque(maxlen=TRACE27)
        self.note, self.evenements = "", []
        self.vue, self.vue_avant = None, None
        self.etat_vu = {"choses": [], "moi": None, "t": 0.}
        self.compte = Counter()

    # -- what the agent tells it
    def voir(self, image, boite, t, commande, rupture=False):
        """Every decision: the things of the frame, followed; the state a controller is called on."""
        self.vue_avant, self.vue = self.vue, vue27(image, boite)
        try:
            self.etat_vu = self.suivi.voir(self.vue, t, commande, rupture)
        except Exception as erreur:
            self.etat_vu = {"choses": [], "moi": None, "t": 0.}
            self.compte["erreurs_suivi"] += 1
            self.note = f"tracker error: {type(erreur).__name__}"
        if rupture:
            self.immobile = 0

    @property
    def etat_pilote(self):
        return "joue" if self.joue else "ombre" if self.essai is not None else ""

    def actif(self):
        """A controller plays or is under test: it is to be called at this decision."""
        return self.joue or self.essai is not None

    def veut_code(self):
        """The coach is asked to think harder when its last controller was refused or dropped."""
        return bool(self.note) and not self.actif()

    def consigne(self, systeme):
        return systeme.replace("\nReply in exactly this format", CONSIGNE27+"\nReply in exactly this format")+CHAMP_CODE27

    def dernier_evenement(self):
        return self.evenements[-1] if self.evenements else ""

    def _evenement(self, t, texte):
        self.evenements = (self.evenements+[f"t={t:.0f}s {texte}"])[-12:]
        return texte

    def brief(self, t):
        lignes = [self.suivi.decrire(t)]
        if self.joue:
            lignes.append(f"CONTROLLER: yours has played for {t-self.depuis:.0f} s ({self.appels} calls).")
        elif self.source is not None:
            lignes.append(f"CONTROLLER: yours is paused ({self.pause}); CODE: keep resumes it.")
        else:
            lignes.append("CONTROLLER: none is running.")
        if self.essai is not None:
            reste = max(0., OMBRE_VIF_S27-(t-self.essai["t"]))
            lignes.append(f"  A newer version is under test ({self.essai['appels']} shadow calls): it takes over in "
                          f"{reste:.0f} s if every call answers. Sending another version restarts that test: say "
                          "CODE: keep unless the code must change.")
        if self.note:
            lignes.append(f"  Your last CODE did not make it: {self.note}")
        if self.trace:
            derniers = list(self.trace)[-6:]
            lignes.append("  recent calls (what it looked for -> how many found; command sent): "
                          + " | ".join(f"{'; '.join(f'{q[0]}{tuple(q[1]) if q[1] else str()}->{q[2]}' for q in quetes) or 'no query'}"
                                       f" => {cmd[:40] or 'keep'}" for quetes, cmd in derniers))
        return "\n".join(lignes)

    def _refuser(self, t, note, compteur):
        self.note = note
        self.compte[compteur] += 1
        self._evenement(t, note)
        return False

    def recevoir(self, code, t):
        """A CODE field of the coach. True when a new version starts its test."""
        if code == "keep":
            if self.source is not None:
                self.renouvele_t = t
                if not self.joue and self.essai is None:     # paused by the guard: it plays again
                    self.joue, self.immobile, self.erreurs = True, 0, 0
                    self.compte["reprises"] += 1
                    self._evenement(t, "controller resumed by the coach")
            return False
        if code == "none":
            if self.actif() or self.source is not None:
                self._arreter(t, "stopped by the coach", oublier=True)
                self.essai = None
            return False
        try:
            source = valider27(code)
        except ValueError as erreur:
            return self._refuser(t, f"refused before running: {erreur}", "refuses")
        if source == self.source:
            self.renouvele_t = t
            if not self.joue and self.essai is None:
                self.joue, self.immobile, self.erreurs = True, 0, 0
            return False
        if self.essai is not None and source == self.essai["source"]:
            return False
        ok, reponse = self.bac.echanger({"code": source, "place": "essai"}, delai=1.)
        if not ok:
            self.essai = None
            return self._refuser(t, f"did not load: {reponse}", "refuses")
        # the replay: the new function on the last states seen (five seconds of real frames), with a memory
        # it does not keep
        echec, durees = None, []
        for _, etat in list(self.suivi.historique):
            debut = perf_counter()
            ok, reponse = self.bac.echanger({"etat": etat, "lignes": LIGNES_MAX27, "essai": True, "place": "essai"})
            durees.append((perf_counter()-debut)*1000)
            if not ok:
                echec = reponse
                break
            echec = self._commande_fausse(reponse.get("cmd", ""))
            if echec:
                break
        if not echec and durees and sorted(durees)[int(.9*(len(durees)-1))] > LENT_MS27:
            echec = f"too slow on replay ({sorted(durees)[int(.9*(len(durees)-1))]:.1f} ms nine times in ten)"
        if echec:
            self.essai = None
            return self._refuser(t, f"failed its replay on recent frames: {echec}", "rejeux_echoues")
        self.essai = {"source": source, "t": t, "appels": 0, "durees": [], "commandes": 0, "rejoues": len(durees)}
        self.note = ""
        self.compte["recus"] += 1
        self._evenement(t, f"new controller under test ({len(source)} characters, replayed on {len(durees)} states)")
        return True

    @staticmethod
    def _commande_fausse(commande):
        """'' when a returned line can be played, else what is wrong with it."""
        if commande in ("", "DONE"):
            return ""
        if re.search(r"\b(nan|inf)\b", commande.lower()):
            return f"returned a non-finite number: {commande[:40]}"
        mots = commande.replace(";", " ").split()
        if not mots or mots[0].lower() not in ("click", "rclick", "clicks", "move", "drag", "tap", "hold", "wait", "type"):
            return f"returned no command: {commande[:40]}"
        return ""

    # -- one decision
    def _essayer(self, t, etat):
        """The version under test answers this decision's state, and does not act. An event when it ends."""
        essai = self.essai
        debut = perf_counter()
        ok, reponse = self.bac.echanger({"etat": etat, "lignes": LIGNES_MAX27, "place": "essai"})
        essai["durees"].append((perf_counter()-debut)*1000)
        essai["appels"] += 1
        self.compte["appels_ombre"] += 1
        probleme = reponse if not ok else self._commande_fausse(reponse.get("cmd", ""))
        if probleme:
            self.essai = None
            self.note = f"dropped during its test: {probleme}"
            self.compte["essais_echoues"] += 1
            return self._evenement(t, self.note)
        essai["commandes"] += int(bool(reponse.get("cmd")))
        if not self.joue:                                    # nothing plays: the coach sees what the test finds
            self.trace.append((reponse.get("trace") or [], reponse.get("cmd", "")))
        if t-essai["t"] < OMBRE_VIF_S27:
            return ""
        durees = sorted(essai["durees"])
        p90 = durees[int(.9*(len(durees)-1))]
        self.essai = None
        if p90 > LENT_MS27:
            self.note = f"dropped after its test: too slow ({p90:.1f} ms nine times in ten)"
            self.compte["essais_echoues"] += 1
            return self._evenement(t, self.note)
        if not essai["commandes"]:
            self.note = "dropped after its test: it never returned a command (wrong colours?)"
            self.compte["essais_echoues"] += 1
            return self._evenement(t, self.note)
        ok, _ = self.bac.echanger({"promouvoir": True}, delai=1.)
        if not ok:
            self.note = "dropped: the sandbox did not take it"
            return self._evenement(t, self.note)
        self.source, self.joue, self.depuis, self.renouvele_t = essai["source"], True, t, t
        self.erreurs = self.immobile = self.appels = 0
        self.derniere, self.durees_ms, self.pause = None, [], ""
        self.trace.clear()
        self.compte["lances"] += 1
        return self._evenement(t, f"controller goes live after {essai['rejoues']} replayed states and "
                                  f"{essai['appels']} shadow calls ({p90:.1f} ms nine times in ten, "
                                  f"{durees[-1]:.1f} ms at most)")

    def pas(self, t, rupture, refus, menu, journal=None):
        """(command, event): the line to play ('' keeps the current input), or None when the model plays this
        decision. The guard comes first and costs nothing: on a scene break, a refused input, a menu, a
        frozen screen, the model has the hand at once."""
        if not self.actif():
            return None, ""
        evenement = ""
        if self.joue:
            if rupture or refus or menu:
                raison = "scene break" if rupture else "refused input" if refus else "menu"
                return None, self._arreter(t, f"handed back: {raison}")
            if t-self.renouvele_t > VIE_S27:
                return None, self._arreter(t, "handed back: not renewed by the coach", oublier=True)
            if self.vue_avant is not None and self.vue.shape == self.vue_avant.shape:
                change = int((np.abs(self.vue.astype(np.int16)-self.vue_avant).max(axis=2) > 30).sum())
                self.immobile = self.immobile+1 if change < 4 else 0
                if self.immobile >= IMMOBILE27:
                    return None, self._arreter(t, "handed back: the screen stopped moving")
        etat = dict(self.etat_vu, t=round(t-self.depuis, 2), journal=journal or [])
        if self.essai is not None and not (rupture or menu):
            evenement = self._essayer(t, etat)
            if self.joue and self.depuis == t:               # it has just taken over: it plays from the next call
                return None, evenement
        if not self.joue:
            return None, evenement
        debut = perf_counter()
        ok, reponse = self.bac.echanger({"etat": etat, "lignes": LIGNES_MAX27, "place": "joue"})
        self.durees_ms.append((perf_counter()-debut)*1000)
        self.appels += 1
        self.compte["appels"] += 1
        probleme = reponse if not ok else self._commande_fausse(reponse.get("cmd", ""))
        if probleme:
            self.erreurs += 1
            self.compte["erreurs"] += 1
            if self.erreurs >= ERREURS_MAX27 or not ok and probleme in ("timeout", "sandbox died"):
                self.note = f"dropped: {probleme}"
                return None, self._arreter(t, self.note, oublier=True)
            return None, evenement
        self.erreurs = 0
        commande = reponse.get("cmd", "")
        self.trace.append((reponse.get("trace") or [], commande))
        if commande == "DONE":
            return None, self._arreter(t, "handed back by the controller")
        if commande and commande == self.derniere and t-self.derniere_t < RENVOI_S27:
            return "", evenement
        if commande:
            self.derniere, self.derniere_t = commande, t
        self.compte["pas"] += 1
        return commande, evenement

    def _arreter(self, t, raison, oublier=False):
        self.joue, self.pause = False, raison
        if oublier:
            self.source = None
        self.compte["arrets"] += 1
        return self._evenement(t, raison)

    def bilan(self):
        durees = sorted(self.durees_ms)
        return {"compte": dict(self.compte), "etat": self.etat_pilote, "evenements": self.evenements[-8:],
                "appel_ms": {"n": len(durees), "p50": durees[len(durees)//2] if durees else None,
                             "p90": durees[int(.9*(len(durees)-1))] if durees else None,
                             "p99": durees[min(len(durees)-1, int(.99*len(durees)))] if durees else None,
                             "max": durees[-1] if durees else None,
                             "part_sous_cible": sum(d <= CIBLE_MS27 for d in durees)/len(durees) if durees else None},
                "joueur_suivi": self.suivi.moi is not None, "choses": len(self.suivi.pistes),
                "rlimit": self.bac.rlimit, "bac": dict(self.bac.compte)}

    def fermer(self):
        self.bac.fermer()
