"""Phase 21: every model reply is one short input program.

The actor sees one screenshot (the game area, under a faint coordinate grid) and answers one line of a small
command language. The line is compiled into one `sequence` counted in game frames: its timed part runs to its
end, its last open hold lasts until the next reply. A coach in a background thread keeps short notes on the
game. Code alone leaves the opening screen (the keys the controls name, then a sweep of clicks) and probes a
screen that ignores the model. Nothing here knows a game.

The loop follows the design published in the competition's public notebooks (one-line programs, start step in
code, grid overlay, background coach: the QwenFN agent by nihilisticneuralnet and the notebooks built on it).
The code is this project's own; the prompts keep the published wording almost word for word, because that
wording is what was measured on the leaderboard."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import threading
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agent.protocole import Action


URL21 = "http://127.0.0.1:19010/v1/chat/completions"
MODELE21 = "phase11-qwen"
IMAGES_S21 = 20              # game frames per second
TRAINE21 = 32                # frames of a final open hold: it covers the next reply, then everything is released
TENUE21 = 6                  # frames of a hold without a duration that is not the last command
PROGRAMME21 = 100            # frames of one program at most
PAS21 = 198                  # steps of one program at most (the harness takes 200)
ENGAGE21 = 1.5               # seconds of a program's timed part that the next reply may not cut
COTE21 = 1024                # long side of the picture the model gets
PETIT21 = 448                # a game area smaller than this is enlarged by a whole factor, 3 at most
FIGE21 = .004                # mean change (0..1) under which the screen did not move
RUPTURE21 = .22              # mean change that is a new scene: level, menu, game over
SONDER21 = 6                 # replies on a frozen screen before scripted probes take every other turn
ACTEUR_JETONS21 = 56
COACH_JETONS21 = 230
COACH_ECART21 = 15.          # game seconds between two coach requests on a steady game
COACH_MIN21 = 6.             # never sooner than this, whatever the screen does
COACH_PERIME21 = 14.         # a coach reply older than this in game time is dropped
NOTE21 = 220                 # characters kept of each coach line
TOLERANCE21 = 20             # colour distance (0-255) still counted as the flat page around the game
ROGNER_MIN21 = .15           # the picture is cut to the game area only when that removes this share of it
ROGNER_COTE21 = .2           # and the game area keeps this share of each side
ROGNER_MARGE21 = .03
ENCRE21 = .10                # a colour covering less than this share of the frame is layout: text, buttons
ENCRE_MIN21 = .01            # a frame with less layout than this cannot be told from another
MEME_ECRAN21 = .6            # share of the opening screen's layout still showing: still on it
OUVERTURE21 = 3.             # the opening screen is the first frame with a layout inside this game time
CANDIDAT21 = 2               # steps between two start candidates (400 ms: time for the game to react)
PATIENCE21 = 10.             # seconds of start candidates on one stay; after that the model plays
GRILLE21 = True

COMMANDES21 = """Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 10 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY           turn the mouse wheel at X Y (DY>0 scrolls down, DY<0 scrolls up, e.g. 300 or -300)
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there."""

ACTEUR21 = f"""You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDES21}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else."""

COACH21 = """You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed while each ran. Work out how this game is played and how to score more. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0. The player sends keyboard keys, mouse clicks, drags and holds, at positions on a 0-999 grid over the screenshot (x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units and are not part of the game).

Tactics by kind of game:
- Clicker / idle / tycoon / management: click the main money source fast, buy upgrades and producers whenever affordable, keep buying.
- Platformer / runner: move toward the goal (usually right), jump over gaps, hazards and enemies, collect items.
- Shooter / arena / space: keep moving, aim at enemies and fire continuously, dodge bullets.
- Puzzle / board / match / line-drawing / grid movement: understand the rule, make deliberate moves that make progress, never repeat moves that did nothing; one tap is one move, holding a key moves once.
- Racing / driving: hold accelerate, steer to stay on the track.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / rhythm / typing: time inputs to what the screen shows.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not.

Reply in exactly this format, one short line each:
STATE: menu, playing or over
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: what the inputs did and did not do so far
PLAN: the best concrete tactic for the next 30 seconds (where to click on the grid, which keys, what to avoid)"""

# probes for a screen that ignores the model's inputs: a menu, a lost focus, a game-over panel
SONDES21 = ("click 500 500", "tap Enter", "tap Space", "click 500 620", "click 500 760", "tap ArrowDown; tap Enter",
            "click 500 380", "hold ArrowRight 600; tap ArrowUp", "click 500 880", "drag 700 500 300 500")

NOMMEES21 = frozenset("ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Control Alt Tab Backspace "
                      "Delete PageUp PageDown Home End Insert".split()) | {f"F{i}" for i in range(1, 13)}
ALIAS21 = {**{n.lower(): n for n in NOMMEES21}, "spacebar": "Space", "return": "Enter", "esc": "Escape",
           "ctrl": "Control", "del": "Delete", "lshift": "Shift", "shiftleft": "Shift", "controlleft": "Control",
           "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "uparrow": "ArrowUp",
           "downarrow": "ArrowDown", "leftarrow": "ArrowLeft", "rightarrow": "ArrowRight", "↑": "ArrowUp",
           "↓": "ArrowDown", "←": "ArrowLeft", "→": "ArrowRight"}
SOURIS_GAUCHE21 = frozenset({"mouse", "lmb", "mouseleft", "leftmouse", "leftclick", "mouse1", "leftbutton", "lclick"})
SOURIS_DROITE21 = frozenset({"rmb", "mouseright", "rightmouse", "rightclick", "mouse2", "rightbutton"})
VERBES21 = {"click": "clic", "lclick": "clic", "rclick": "droit", "rightclick": "droit", "dblclick": "double",
            "doubleclick": "double", "clicks": "clics", "move": "viser", "hover": "viser", "aim": "viser",
            "drag": "glisser", "swipe": "glisser", "scroll": "molette", "wheel": "molette", "tap": "appui",
            "press": "appui", "key": "appui", "hold": "tenir", "keys": "tenir", "wait": "attendre",
            "sleep": "attendre", "idle": "attendre", "skip": "attendre", "noop": "attendre", "type": "ecrire"}
NOMBRE21 = re.compile(r"-?\d+(?:\.\d+)?$")
CHAMP21 = re.compile(r"^\s*(STATE|SCREEN|SCORE|LEARNED|PLAN)\s*:\s*(.*)$", re.I | re.M)
MOTS_TOUCHES21 = {"space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter", "shift": "Shift",
                  "escape": "Escape", "tab": "Tab", "ctrl": "Control", "control": "Control"}
# where a start button usually is: the centre column from the top down (a menu lists its main button first),
# then the columns beside it
BALAYAGE21 = tuple((x, y) for x in (500, 300, 700) for y in range(200, 930, 60))
LANCER21 = re.compile(r"\b(start|begin|play|restart|again|continue)")
LETTRE21 = re.compile(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])")


# ---- the command language ----

@dataclass(frozen=True)
class Op21:
    nom: str                   # clic | clics | viser | glisser | molette | appui | tenir | attendre | ecrire
    xy: tuple | None = None    # on the 0-999 grid
    xy2: tuple | None = None
    touches: tuple = ()
    boutons: tuple = ()
    n: int = 1                 # repeats; the wheel turn for molette
    ms: int | None = None      # None on a hold: open, it lasts until the next reply
    texte: str = ""


def touche21(mot):
    """The key name the harness takes for a word of the model, or None."""
    t = str(mot).strip().strip("\"'`.,:[]{}()")
    if not t:
        return None
    bas = t.lower()
    if bas in ALIAS21:
        return ALIAS21[bas]
    if len(t) == 1:
        return bas if "!" <= t <= "~" else None
    code = re.fullmatch(r"key([a-z])|digit(\d)", bas)
    if code:
        return code.group(1) or code.group(2)
    return None


def ligne21(texte):
    """The line of a reply that holds the commands."""
    texte = texte.replace("`", " ").replace("*", " ")
    nomme = re.search(r"ACT\s*:\s*([^\n]*)", texte)
    if nomme and nomme.group(1).strip():
        return nomme.group(1)
    lignes = [l for l in texte.splitlines() if l.strip()]
    for l in lignes:
        if l.replace(";", " ").split()[0].lower().rstrip(":") in VERBES21:
            return l
    return lignes[0] if lignes else ""


def _borne21(v, bas, haut):
    return max(bas, min(haut, int(v)))


def _op21(verbe, nombres, noms, partie):
    def point(i=0):
        return (_borne21(nombres[i], 0, 999), _borne21(nombres[i+1], 0, 999))

    if verbe in ("clic", "droit") and len(nombres) >= 2:
        return Op21("clic", point(), boutons=("left" if verbe == "clic" else "right",))
    if verbe == "double" and len(nombres) >= 2:
        return Op21("clics", point(), n=2)
    if verbe == "clics" and len(nombres) >= 2:
        return Op21("clics", point(), n=_borne21(nombres[2], 1, 40) if len(nombres) >= 3 else 10)
    if verbe == "viser" and len(nombres) >= 2:
        return Op21("viser", point(), ms=_borne21(nombres[2], 0, 3000) if len(nombres) >= 3 else 0)
    if verbe == "glisser" and len(nombres) >= 4:
        return Op21("glisser", point(0), point(2))
    if verbe == "molette" and len(nombres) >= 3:
        tour = _borne21(nombres[2], -2000, 2000)
        return Op21("molette", point(), n=tour) if tour else None
    if verbe == "appui":
        touches = [k for k in (touche21(t) for mot in noms for t in mot.split("+")) if k]
        if not touches and nombres and 0 <= nombres[0] <= 9:      # "tap 1": the digit is the key
            touches, nombres = [str(int(nombres[0]))], nombres[1:]
        if len(touches) == 1:
            return Op21("appui", touches=tuple(touches), n=_borne21(nombres[0], 1, 20) if nombres else 1)
        return Op21("tenir", touches=tuple(dict.fromkeys(touches)), ms=120) if touches else None
    if verbe == "tenir":
        touches, boutons = [], []
        for mot in noms:
            for t in mot.split("+"):
                bas = t.lower().strip()
                if bas in SOURIS_GAUCHE21:
                    boutons.append("left")
                elif bas in SOURIS_DROITE21:
                    boutons.append("right")
                elif touche21(t):
                    touches.append(touche21(t))
        if not touches and not boutons:
            return None
        xy, ms = None, None
        if len(nombres) >= 3:
            xy, ms = point(), nombres[2]
        elif len(nombres) == 2:
            xy = point()
        elif len(nombres) == 1:
            ms = nombres[0]
        return Op21("tenir", xy, touches=tuple(dict.fromkeys(touches))[:6], boutons=tuple(sorted(set(boutons))),
                    ms=None if ms is None else _borne21(ms, 0, 3000))
    if verbe == "attendre":
        return Op21("attendre", ms=_borne21(nombres[0], 0, 3000) if nombres else 300)
    if verbe == "ecrire":
        mots = partie.split(None, 1)
        texte = mots[1].strip().strip("\"'")[:30] if len(mots) > 1 else ""
        return Op21("ecrire", texte=texte) if texte else None
    return None


def lire21(texte):
    """A reply of the model -> its program, a list of Op21; what is not a command is left out."""
    ops = []
    for partie in re.split(r"[;|]", ligne21(texte or "")):
        mots = re.sub(r"[,()=]", " ", partie).split()
        if not mots:
            continue
        verbe, reste = VERBES21.get(mots[0].lower().rstrip(":")), mots[1:]
        if verbe is None:
            if len(mots[0]) < 2 or not touche21(mots[0].split("+")[0]):
                continue
            verbe, reste = "tenir", mots                     # "ArrowRight 300": a bare key name is a hold
        try:
            op = _op21(verbe, [float(m) for m in reste if NOMBRE21.match(m)],
                       [m for m in reste if not NOMBRE21.match(m)], partie)
        except (ValueError, IndexError, OverflowError):
            op = None
        if op is not None:
            ops.append(op)
        if len(ops) == 12:
            break
    return ops


def ecrire21(ops):
    """The program back as one line: what the log shows the model, and the name of a program that did nothing."""
    parties = []
    for o in ops:
        if o.nom == "clic":
            parties.append(f"{'click' if o.boutons == ('left',) else 'rclick'} {o.xy[0]} {o.xy[1]}")
        elif o.nom == "clics":
            parties.append(f"clicks {o.xy[0]} {o.xy[1]} {o.n}")
        elif o.nom == "viser":
            parties.append(f"move {o.xy[0]} {o.xy[1]}"+(f" {o.ms}" if o.ms else ""))
        elif o.nom == "glisser":
            parties.append(f"drag {o.xy[0]} {o.xy[1]} {o.xy2[0]} {o.xy2[1]}")
        elif o.nom == "molette":
            parties.append(f"scroll {o.xy[0]} {o.xy[1]} {o.n}")
        elif o.nom == "appui":
            parties.append(f"tap {o.touches[0]}"+(f" {o.n}" if o.n > 1 else ""))
        elif o.nom == "tenir":
            quoi = "+".join([*o.touches, *("Mouse" if b == "left" else "RMB" for b in o.boutons)])
            parties.append(f"hold {quoi}"+(f" {o.xy[0]} {o.xy[1]}" if o.xy else "")
                           + ("" if o.ms is None else f" {o.ms}"))
        elif o.nom == "attendre":
            parties.append(f"wait {o.ms}")
        elif o.nom == "ecrire":
            parties.append(f"type {o.texte}")
    return "; ".join(parties)


# ---- a program -> one action of the harness ----

def _images21(ms):
    return max(1, round(ms*IMAGES_S21/1000))


def compiler21(ops, largeur, hauteur, pointeur=None, cadre=None, sequence=True):
    """(Action, seconds of its timed part, pointer after it). The 0-999 grid covers `cadre` (x0, y0, x1, y1 in
    screen pixels), the whole screen without one. One command that a plain tool plays is sent as that tool."""
    x0, y0, x1, y1 = cadre or (0, 0, largeur, hauteur)

    def pixel(xy):
        return (_borne21(round(x0+xy[0]*(max(1, x1-x0)-1)/999), 0, max(0, largeur-1)),
                _borne21(round(y0+xy[1]*(max(1, y1-y0)-1)/999), 0, max(0, hauteur-1)))

    if not ops:
        return Action("skip", {}, {}), 0., pointeur
    seul = next((o for o in ops if o.nom == "molette"), ops[0] if len(ops) == 1 or not sequence else None)
    if seul is not None:
        if seul.nom == "molette":
            x, y = pixel(seul.xy)
            return Action("scroll", {"x": x, "y": y, "dy": seul.n}, {}), 0., (x, y)
        if seul.nom in ("clic", "clics"):
            x, y = pixel(seul.xy)
            if seul.nom == "clic" or not sequence:
                bouton = {} if seul.boutons in ((), ("left",)) else {"button": seul.boutons[0]}
                return Action("click", {"x": x, "y": y, **bouton}, {}), 0., (x, y)
        if seul.nom == "appui" and (seul.n == 1 or not sequence):
            return Action("press_key", {"key": seul.touches[0]}, {}), 0., pointeur
        if seul.nom == "viser" and (not seul.ms or not sequence):
            x, y = pixel(seul.xy)
            return Action("move", {"x": x, "y": y}, {}), 0., (x, y)
        if seul.nom == "glisser":
            (x, y), (x2, y2) = pixel(seul.xy), pixel(seul.xy2)
            return Action("drag", {"x": x, "y": y, "x2": x2, "y2": y2}, {}), 0., (x2, y2)
        if not sequence:
            if seul.nom == "tenir" and seul.touches:
                return (Action("hold_keys", {"keys": list(seul.touches), "duration_ms": seul.ms or TRAINE21*50}, {}),
                        0., pointeur)
            return Action("skip", {}, {}), 0., pointeur
    pas, total, ouvert, ici, centre = [], 0, 0, pointeur, pixel((500, 500))

    def ajouter(images, touches=(), boutons=(), point=None):
        nonlocal total, ici
        if len(pas) >= PAS21 or total >= PROGRAMME21:
            return
        ici = point or ici
        images = min(int(images), PROGRAMME21-total)
        pas.append({"keys": list(touches), "buttons": list(boutons), "duration_frames": images,
                    **({} if ici is None else {"x": ici[0], "y": ici[1]})})
        total += images

    for i, o in enumerate(ops):
        if o.nom == "clic":
            ajouter(2, boutons=o.boutons, point=pixel(o.xy))
            ajouter(1)
        elif o.nom == "clics":
            for _ in range(o.n):
                ajouter(1, boutons=("left",), point=pixel(o.xy))
                ajouter(1)
        elif o.nom == "viser":
            ajouter(_images21(o.ms or 0), point=pixel(o.xy))
        elif o.nom == "glisser":
            (ax, ay), (bx, by) = pixel(o.xy), pixel(o.xy2)
            etapes = _borne21(math.ceil(math.hypot(bx-ax, by-ay)/40), 4, 12)
            ajouter(1, point=(ax, ay))
            ajouter(1, boutons=("left",))
            for k in range(1, etapes+1):
                ajouter(1, boutons=("left",), point=(round(ax+(bx-ax)*k/etapes), round(ay+(by-ay)*k/etapes)))
            ajouter(1, boutons=("left",))
            ajouter(1)
        elif o.nom == "appui":
            for _ in range(o.n):
                ajouter(2, touches=o.touches)
                ajouter(1)
        elif o.nom == "tenir":
            dernier = i == len(ops)-1
            images = (TRAINE21 if dernier else TENUE21) if o.ms is None else _images21(o.ms) if o.ms else 0
            if images:
                avant = total
                point = pixel(o.xy) if o.xy else centre if o.boutons and ici is None else None
                ajouter(images, o.touches, o.boutons, point)
                if dernier and o.ms is None:
                    ouvert = total-avant
        elif o.nom == "attendre" and o.ms:
            ajouter(_images21(o.ms))
        elif o.nom == "ecrire":
            for lettre in o.texte:
                if " " <= lettre <= "~":
                    ajouter(1, touches=("Space" if lettre == " " else lettre.lower(),))
                    ajouter(1)
    if not pas:
        return Action("skip", {}, {}), 0., pointeur
    pas.append({"keys": [], "buttons": [], "duration_frames": 0, **({} if ici is None else {"x": ici[0], "y": ici[1]})})
    return Action("sequence", {"steps": pas}, {}), min((total-ouvert)/IMAGES_S21, ENGAGE21), ici


# ---- pixels ----

def reduit21(image):
    return np.asarray(image.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32)/255.


def cle21(reduit):
    """A coarse name of a screen, the same under small changes (a timer, a counter)."""
    return hashlib.md5((reduit[::6, ::6]*7).astype(np.uint8).tobytes()).hexdigest()[:12]


def contenu21(image):
    """The box (image pixels) of what differs from the flat colour around the image; None when the border is
    not one flat colour: the game reaches the edge of the page."""
    largeur, hauteur = image.size
    k = 4 if min(largeur, hauteur) >= 400 else 1
    a = np.asarray(image.reduce(k) if k > 1 else image, dtype=np.int16)
    bord = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3), a[:, :2].reshape(-1, 3),
                           a[:, -2:].reshape(-1, 3)])
    fond = np.median(bord, axis=0)
    if (np.abs(bord-fond).max(1) > TOLERANCE21).mean() > .03:
        return None
    masque = np.abs(a-fond).max(2) > TOLERANCE21
    lignes, colonnes = np.flatnonzero(masque.sum(1) >= 2), np.flatnonzero(masque.sum(0) >= 2)
    if not lignes.size or not colonnes.size:
        return (largeur/2, hauteur/2, largeur/2, hauteur/2)        # a blank screen: an empty box
    sx, sy = largeur/a.shape[1], hauteur/a.shape[0]
    return (colonnes[0]*sx, lignes[0]*sy, (colonnes[-1]+1)*sx, (lignes[-1]+1)*sy)


class Cadre21:
    """The game area inside the page, grown over the game: what the model is shown and what its grid covers."""

    def __init__(self):
        self.union, self.plein, self.image, self.ecran = None, False, None, None

    def voir(self, image, largeur, hauteur):
        self.image = self.ecran = None
        if self.plein:
            return
        boite = contenu21(image)
        if boite is None:
            self.plein = True                                      # the whole frame for the rest of this game
            return
        u = self.union
        self.union = boite if u is None else (min(u[0], boite[0]), min(u[1], boite[1]), max(u[2], boite[2]),
                                              max(u[3], boite[3]))
        l, h = image.size
        x0, y0 = max(0., self.union[0]-ROGNER_MARGE21*l), max(0., self.union[1]-ROGNER_MARGE21*h)
        x1, y1 = min(float(l), self.union[2]+ROGNER_MARGE21*l), min(float(h), self.union[3]+ROGNER_MARGE21*h)
        if x1-x0 < ROGNER_COTE21*l or y1-y0 < ROGNER_COTE21*h or (x1-x0)*(y1-y0) > (1-ROGNER_MIN21)*l*h:
            return
        self.image = tuple(round(v) for v in (x0, y0, x1, y1))
        self.ecran = (round(x0*largeur/l), round(y0*hauteur/h), round(x1*largeur/l), round(y1*hauteur/h))

    def vue(self, image):
        """What the model sees: the game area, enlarged when small, the grid on top."""
        vue = image.crop(self.image) if self.image else image.copy()
        cote = max(vue.size)
        if cote < PETIT21:
            k = min(3, -(-PETIT21//cote))
            vue = vue.resize((vue.size[0]*k, vue.size[1]*k), Image.NEAREST)
        vue.thumbnail((COTE21, COTE21))
        return quadriller21(vue) if GRILLE21 else vue


def quadriller21(image):
    """Faint lines every 100 units of the 0-999 grid, labelled on the top and left edges."""
    fond = image.convert("RGBA")
    l, h = fond.size
    calque = Image.new("RGBA", fond.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(calque)
    corps = max(10, min(l, h)//45)
    try:
        police = ImageFont.load_default(size=corps)
    except TypeError:
        police = ImageFont.load_default()
    for v in range(100, 1000, 100):
        x, y = round(v*(l-1)/999), round(v*(h-1)/999)
        d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
        d.line([(0, y), (l, y)], fill=(255, 0, 255, 46), width=1)
        for tx, ty in ((x+2, 1), (1, y+1)):
            d.rectangle([tx-1, ty-1, tx+3*corps*.62, ty+corps+1], fill=(0, 0, 0, 120))
            d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=police)
    return Image.alpha_composite(fond, calque).convert("RGB")


class Ecran21:
    """A frame as 96x60 colour cells. Its layout is the cells of the colours that cover little of it (text,
    buttons, small objects): large even areas stay when a menu goes, the layout does not."""

    def __init__(self, image):
        a = np.asarray(image.resize((96, 60), Image.NEAREST), dtype=np.uint16) >> 5
        self.cases = (a[..., 0] << 6 | a[..., 1] << 3 | a[..., 2]).ravel()
        compte = np.bincount(self.cases, minlength=512)
        self.encre = np.flatnonzero(compte[self.cases] < ENCRE21*self.cases.size)

    def lisible(self):
        return self.encre.size >= ENCRE_MIN21*self.cases.size

    def montre(self, autre):
        """Share of the layout of `autre` that this frame still shows."""
        if not autre.lisible():
            return 0.
        return float((self.cases[autre.encre] == autre.cases[autre.encre]).mean())


def candidats21(controles):
    """Programs that may start or restart a game, read from the controls text alone, most likely first: the
    keys the text ties to starting, then, when it says to click, a sweep of clicks down the middle."""
    lignes = []
    for phrase in re.split(r"(?<=[.;])\s+", controles or ""):
        bas = phrase.lower()
        if not LANCER21.search(bas):
            continue
        lignes += [f"tap {touche}" for mot, touche in MOTS_TOUCHES21.items() if re.search(rf"\b{mot}\b", bas)]
        if "any key" in bas:
            lignes.append("tap Space")
        for lettre in LETTRE21.findall(phrase):
            if lettre not in "AI" or re.search(rf"\b(press|key)\s+{lettre}\b", phrase):
                lignes.append(f"tap {lettre.lower()}")
        if "click" in bas:
            lignes += [f"click {x} {y}" for x, y in BALAYAGE21]
    if not lignes:
        lignes = ["tap Space", "tap Enter"]+[f"click {x} {y}" for x, y in BALAYAGE21[:13]]
    return list(dict.fromkeys(lignes))


# ---- the model ----

class Client21:
    """The local model server: one picture or several and a text in, a text out; thinking off."""

    def __init__(self, url=URL21, modele=MODELE21, ouvrir=urlopen):
        self.url, self.modele, self.ouvrir = url, modele, ouvrir

    @staticmethod
    def _image(image):
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG", quality=90)
        return {"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,"+base64.b64encode(tampon.getvalue()).decode()}}

    def demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        corps = {"model": self.modele, "max_tokens": int(jetons), "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True,
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": [*map(self._image, images), {"type": "text", "text": texte}]}]}
        if ligne:
            corps["stop"] = ["\n"]
        requete = Request(self.url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
        with self.ouvrir(requete, timeout=15 if ligne else 60) as reponse:
            message = json.loads(reponse.read())["choices"][0]["message"]
        texte = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", texte).strip()


class Coach21:
    """One coach request at a time, in a thread: step() never waits for it."""

    def __init__(self, client):
        self.client, self.fil, self.boite = client, None, None

    def libre(self, partie):
        return self.fil is None or not self.fil.is_alive() or self.boite is None or self.boite["partie"] != partie

    def lancer(self, partie, t, systeme, images, texte):
        boite = {"partie": partie, "t": t, "texte": "", "erreur": None, "ms": None}

        def travail():
            debut = perf_counter()
            try:
                boite["texte"] = self.client.demander(systeme, images, texte, COACH_JETONS21, ligne=False)
            except Exception as erreur:
                boite["erreur"] = f"{type(erreur).__name__}: {erreur}"[:160]
            boite["ms"] = (perf_counter()-debut)*1000

        self.boite, self.fil = boite, threading.Thread(target=travail, daemon=True)
        self.fil.start()

    def recevoir(self):
        """The finished request's box, once."""
        if self.boite is None or self.fil.is_alive():
            return None
        boite, self.boite = self.boite, None
        return boite


# ---- the agent ----

class AgentPhase21:
    def __init__(self, client=None):
        self.client = client or Client21()
        self.coach = Coach21(self.client)
        self.partie = 0
        self.dernier_t = -1.
        self.brief = None
        self.statistiques = {"decisions": 0, "reponses": 0, "macros_strictes": 0, "refus": 0, "erreurs_inference": 0,
                             "coach_reponses": 0, "coach_erreurs": 0, "coach_appliques": 0, "conseils_perimes": 0,
                             "depart21": 0, "sorties_depart21": 0, "engages21": 0, "sondes21": 0, "repetes21": 0,
                             "vides21": 0, "parties21": 0}
        self.latences_inference_ms, self.latences_coach_ms, self.ages_application_ms = [], [], []
        self.reponses_valides, self.reponses_invalides, self.erreurs_vlm = [], [], []
        self._nouvelle()

    def _nouvelle(self):
        self.partie += 1
        self.statistiques["parties21"] += 1
        self.etat_semantique = "PLAYING"
        self.pas = 0
        self.notes, self.lectures = "", deque(maxlen=6)
        self.coach_t = None
        self.journal = deque(maxlen=8)            # {"t", "cmd", "change", "actif", "cle", "ops", "engage"}
        self.images = deque(maxlen=48)            # (game seconds, jpeg)
        self.reduit = None
        self.fige = 0
        self.fenetre = 0.                         # largest change since the last reply of the model
        self.pointeur = None
        self.sequence, self.refus_suite, self.dernier_outil = True, 0, None
        self.sans_effet = {}                      # screen name -> programs that changed nothing there
        self.sonde = 0
        self.en_cours = self.suivant = None       # the entry running now; the entry sent at the last step
        self.engage_fin = -1.
        self.latence = .4                         # game seconds from a reply to the start of its program
        self.cadre = Cadre21()
        self.ouverture = None                     # Ecran21 of the opening screen
        self.sur_ouverture, self.ouverture_t, self.candidat_i = False, 0., 0
        self.candidats, self.a_marche, self.dernier_candidat = [], None, None
        self.modele_joue = False                  # this stay on the opening screen was handed to the model

    @property
    def index_partie(self):
        """Games seen so far, under the name the relay check reads on every agent of this project."""
        return self.partie

    # ---- one decision ----
    def step(self, obs, tools):
        try:
            action = self._decider(obs)
        except Exception as erreur:
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            action = Action("skip", {}, {"phase21": "erreur"})
        self.statistiques["decisions"] += 1
        return action

    def _decider(self, obs):
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        info = getattr(obs, "info", None) or {}
        retour = getattr(obs, "last_action", None) or {}
        brief = str(info.get("description", ""))
        relance = any(d.get("code") in ("reload", "relaunch") for d in retour.get("dropped") or ())
        if (relance or t < self.dernier_t-.5 or (t == self.dernier_t and not retour and self.pas)
                or (self.brief is not None and brief != self.brief)):
            self._nouvelle()
        self.brief, self.dernier_t = brief, t
        image = Image.open(io.BytesIO(obs.image)).convert("RGB")
        largeur, hauteur = int(info.get("width") or image.size[0]), int(info.get("height") or image.size[1])
        if not self.pas:
            self.candidats = candidats21(info.get("controls", ""))

        # the change over the interval that just ended belongs to the program that ran in it, not to the one
        # sent at the last step: that one starts now
        reduit = reduit21(image)
        delta = 1. if self.reduit is None else float(np.abs(reduit-self.reduit).mean())
        actif = max(delta, self._mouvement(obs)) if self.reduit is not None else 1.
        if self.en_cours is not None and self.reduit is not None:
            self.en_cours["change"] = max(self.en_cours["change"] or 0., delta)
            self.en_cours["actif"] = max(self.en_cours["actif"], actif)
        if self.suivant is not None:
            self._clore(self.en_cours)
            self.en_cours, self.suivant = self.suivant, None
            self.latence = min(1.5, max(.2, .7*self.latence+.3*(t-self.en_cours["t"])))
            self.engage_fin = t+self.en_cours["engage"]
        self.fenetre = max(self.fenetre, actif)
        self.reduit = reduit
        cle = cle21(reduit)
        refus = self._refus(retour)
        if isinstance(retour.get("wall_latency_s"), (int, float)):
            self.ages_application_ms.append(retour["wall_latency_s"]*1000)
        self.cadre.voir(image, largeur, hauteur)
        self.images.append((t, obs.image))
        self.pas += 1
        self._conseiller(info, t, delta, refus, cle)

        depart = self._depart(image, t)
        if depart is not None:
            return self._hors_journal(depart, largeur, hauteur)
        # the timed part of the running program goes to its end: a reply now would cut "move, then jump"
        if (self.en_cours is not None and t+self.latence < self.engage_fin-.05 and delta <= RUPTURE21
                and not refus):
            self.statistiques["engages21"] += 1
            return Action("skip", {}, {"phase21": "engage"})

        self.fige = self.fige+1 if self.fenetre < FIGE21 else 0
        self.fenetre = 0.
        if self.fige >= SONDER21 and self.fige % 2 == 0:
            mode, texte = "sonde", SONDES21[self.sonde % len(SONDES21)]
            self.sonde += 1
            self.statistiques["sondes21"] += 1
        else:
            mode, texte = "acteur", self._acteur(image, info, t, refus, cle)
        ops = lire21(texte)
        if mode == "acteur":
            if ops:
                self.statistiques["macros_strictes"] += 1
                self.reponses_valides = (self.reponses_valides+[texte[:120]])[-12:]
            else:
                self.statistiques["vides21"] += 1
                self.reponses_invalides = (self.reponses_invalides+[texte[:120]])[-12:]
                if self.fige < 3:                 # no dead turn: what moved the screen last plays again
                    ops, mode = self._dernier_bon(), "repete"
                    self.statistiques["repetes21"] += bool(ops)
        return self._envoyer(ops, mode, largeur, hauteur, t, cle)

    def _mouvement(self, obs):
        vues = list(getattr(obs, "frames", None) or ())
        if len(vues) < 2:
            return 0.
        try:
            premier, dernier = (reduit21(Image.open(io.BytesIO(v[1]))) for v in (vues[0], vues[-1]))
        except Exception:
            return 0.
        return float(np.abs(dernier-premier).mean())

    def _refus(self, retour):
        """The harness's words when it refused the previous reply, else ''."""
        if retour.get("ok", True) is not False:
            if self.dernier_outil == "sequence":
                self.refus_suite = 0
            return ""
        self.statistiques["refus"] += 1
        if self.dernier_outil == "sequence":
            self.refus_suite += 1
            if self.refus_suite >= 3:
                self.sequence = False             # programs keep being refused: plain tools from now on
        return str(retour.get("error") or "refused")[:160]

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle):
        action, engage, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, self.cadre.ecran,
                                                   self.sequence)
        self.dernier_outil = action.tool
        cmd = ecrire21(ops) or "skip"
        entree = {"t": t, "cmd": cmd, "change": None, "actif": 0., "cle": cle if ops else None,
                  "ops": ops if mode in ("acteur", "repete") and ops else None, "engage": engage}
        self.journal.append(entree)
        self.suivant = entree
        action.meta["phase21"] = f"{mode}: {cmd}"[:200]
        return action

    def _hors_journal(self, ops, largeur, hauteur):
        if not ops:
            return Action("skip", {}, {"phase21": "depart"})
        action, _, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, None, self.sequence)
        self.dernier_outil = action.tool
        action.meta["phase21"] = f"depart: {ecrire21(ops)}"[:200]
        return action

    def _clore(self, entree):
        """A program was replaced: if the screen never moved while it ran, it did nothing on that screen."""
        if entree is not None and entree["cle"] and entree["change"] is not None and entree["actif"] < FIGE21:
            self.sans_effet.setdefault(entree["cle"], set()).add(entree["cmd"])

    def _dernier_bon(self):
        for e in reversed(list(self.journal)[-5:]):
            if e["ops"] and e["change"] is not None and e["actif"] >= FIGE21:
                return e["ops"]
        return []

    def _boucle(self):
        """The same program four times, or two alternating, while the screen barely changed."""
        if len(self.journal) < 4:
            return False
        fin = list(self.journal)[-4:]
        noms = [e["cmd"] for e in fin]
        if len(set(noms)) > 2 or (len(set(noms)) == 2 and not (noms[0] == noms[2] and noms[1] == noms[3])):
            return False
        changes = [e["change"] for e in fin if e["change"] is not None]
        return bool(changes) and max(changes) < .008

    # ---- the start step ----
    def _depart(self, image, t):
        """While the frame still shows the opening screen's layout: the next start candidate (a program), [] to
        let the last one take effect, None when the model plays."""
        ecran = Ecran21(image)
        if self.ouverture is None and t <= OUVERTURE21 and ecran.lisible():
            self.ouverture = ecran
        sur = self.ouverture is not None and ecran.montre(self.ouverture) >= MEME_ECRAN21
        if sur and not self.sur_ouverture:
            self.ouverture_t, self.candidat_i, self.modele_joue = t, 0, False
        if self.sur_ouverture and not sur:
            self.statistiques["sorties_depart21"] += 1
            if not self.modele_joue:
                self.a_marche = self.dernier_candidat
        self.sur_ouverture = sur
        if sur and not self.modele_joue and t-self.ouverture_t >= PATIENCE21:
            self.modele_joue = True               # not a menu, or not one these inputs leave
        if not sur or self.modele_joue:
            self.etat_semantique = "PLAYING"
            return None
        self.etat_semantique = "MENU"
        self.statistiques["depart21"] += 1
        if self.pas % CANDIDAT21:
            return []
        ordre = list(dict.fromkeys(c for c in (self.a_marche, *self.candidats) if c))
        self.dernier_candidat = ordre[self.candidat_i % len(ordre)]
        self.candidat_i += 1
        return lire21(self.dernier_candidat)

    # ---- the prompts ----
    @staticmethod
    def _brief(info):
        lignes = [f"{nom.capitalize()}: {info[nom]}" for nom in ("title", "genre") if info.get(nom)]
        return "\n".join([*lignes, f"Brief: {info.get('description', '')}", f"Controls: {info.get('controls', '')}"])

    @staticmethod
    def _temps(info, t):
        reste = info.get("remaining_s")
        return f"Game time: {t:.0f} s played"+(f", {float(reste):.0f} s left." if reste is not None else ".")

    def _journal(self, n):
        lignes = [f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: "
                  + ("not seen yet" if e["change"] is None else f"{100*e['change']:.1f}%")
                  for e in list(self.journal)[-n:]]
        return "\n".join(lignes) if lignes else "  (none yet)"

    def _alertes(self, refus, cle):
        alertes = []
        if refus:
            alertes.append(f"The game refused your previous input: {refus}")
        if self.fige >= 3:
            alertes.append(f"The screen has not changed for {self.fige} replies: your inputs are not working. "
                           "Try something different (click a visible button, Enter, Space, other keys).")
        if self._boucle():
            alertes.append("You repeated the same input 4 times with almost no effect. Change it.")
        morts = sorted(self.sans_effet.get(cle, ()))[:5]
        if morts:
            alertes.append("On this screen these inputs did nothing: "+" | ".join(m[:60] for m in morts))
        return "\n".join(alertes)

    def _acteur(self, image, info, t, refus, cle):
        texte = [self._brief(info), self._temps(info, t)]
        if self.notes:
            texte.append("NOTES from your coach:\n"+self.notes)
        texte.append("Recent inputs (oldest first):\n"+self._journal(4))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        texte.append("The screenshot is NOW. Your commands:")
        debut = perf_counter()
        try:
            reponse = self.client.demander(ACTEUR21, [self.cadre.vue(image)], "\n".join(texte), ACTEUR_JETONS21,
                                           ligne=True, temperature=.35 if self.fige >= 2 or self._boucle() else 0.)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            return ""
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.statistiques["reponses"] += 1
        return reponse

    def _conseiller(self, info, t, delta, refus, cle):
        boite = self.coach.recevoir()
        if boite is not None:
            self.latences_coach_ms.append(boite["ms"])
            if boite["erreur"]:
                self.statistiques["coach_erreurs"] += 1
                self.erreurs_vlm = (self.erreurs_vlm+["coach "+boite["erreur"]])[-12:]
            elif boite["partie"] != self.partie or t-boite["t"] > COACH_PERIME21:
                self.statistiques["conseils_perimes"] += 1
            else:
                self.statistiques["coach_reponses"] += 1
                self._noter(boite["texte"], boite["t"])
        depuis = None if self.coach_t is None else t-self.coach_t
        if not (depuis is None or depuis >= COACH_ECART21
                or (depuis >= COACH_MIN21 and (self.fige >= 3 or delta > RUPTURE21 or self._boucle()))):
            return
        if not self.coach.libre(self.partie):
            return
        vues = self._vues_coach(t)
        texte = [self._brief(info), self._temps(info, t)]
        if self.notes:
            texte.append("Your previous notes:\n"+self.notes)
        if self.lectures:
            texte.append("Score readings so far: "+", ".join(f"{quand:.0f}s: {score}" for quand, score in self.lectures))
        texte.append("Recent inputs (oldest first):\n"+self._journal(8))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        ages = ", ".join(f"{t-quand:.0f} s ago" for quand, _ in vues[:-1])
        texte.append(f"Screenshots: {ages+', ' if ages else ''}and NOW (last).")
        self.coach.lancer(self.partie, t, COACH21, [vue for _, vue in vues], "\n".join(texte))
        self.coach_t = t

    def _vues_coach(self, t):
        """The frames about 8 s and 3 s ago and now, all cut to the current game area: one frame of reference
        for every picture and for the coordinates of the notes."""
        images = list(self.images)
        choisies = []
        for age in (8., 3.):
            avant = [i for i in images[:-1] if i[0] <= t-age+.6]
            if avant and all(avant[-1][0] != c[0] for c in choisies):
                choisies.append(avant[-1])
        return [(quand, self.cadre.vue(Image.open(io.BytesIO(jpeg)).convert("RGB")))
                for quand, jpeg in [*choisies, images[-1]]]

    def _noter(self, texte, t):
        champs = {nom.upper(): valeur.strip() for nom, valeur in CHAMP21.findall(texte)}
        notes = [f"{nom}: {champs[nom][:NOTE21]}" for nom in ("SCREEN", "LEARNED", "PLAN") if champs.get(nom)]
        if notes:
            self.notes = "\n".join(notes)
            self.statistiques["coach_appliques"] += 1
        score = champs.get("SCORE", "")
        if score and score != "?":
            self.lectures.append((t, score[:24]))
        # the coach saw play on what code took for a menu: the opening screen is the game itself
        if self.sur_ouverture and champs.get("STATE", "").lower().startswith("playing"):
            self.modele_joue = True

    def bilan21(self):
        return {"notes": self.notes[:400], "lectures": list(self.lectures), "fige": self.fige,
                "cadre": self.cadre.ecran, "a_marche": self.a_marche, "sequence": self.sequence}
