"""Phase 28: what code measures on every frame, given to the agent and to the coach's controllers.

Phase 27's controllers looked for the player and the targets by colour on a small view, five times a second;
at the end of 51 measured games the player was known in one. Here every frame of the game goes through the
Phase 26 hot lane (camera estimate, segmentation, identity tracker) and the causal matrix measured from the
agent's own inputs, and what they find is handed over as plain data:

- player(): the thing the direction keys move, proven from the inputs, with its speed;
- moving(): the moving things, nearest first; salient(): the still things that are rare on screen;
- diff_zones(): the zones that changed during the last step; hud_delta(): what the HUD's counters did;
- echo(cmd): on a still screen, what that exact command did the last time it was played from that exact
  screen (a transition model learned from real differences, the animated cells left out of every signature).

The same measures serve the agent itself: keys proven to move the player another way than their names say are
translated (under a stricter gate than Phase 26's: a permutation moves two keys at least, and a translation
that the next pushes contradict is withdrawn), and the still boxes of a panel are numbered so that a click
names a mark instead of guessing coordinates. Nothing here knows a game.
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
import zlib
from collections import Counter, deque
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from agent.codepolicy27 import (_ATTRIBUTS27, _BLOC27, _CODE27, _INTERDITS27, _NOMS27, LENT_MS27, LIGNES_MAX27,
                                REJEU27, SOURCE_MAX27, Bac27, Pilotage27, vue27)
from agent.controle26 import AXES26, NOMS_SENS26, R2_INVERSION26, Causal26, Chronologie26, Rotation26, sens26
from agent.hud_ocr26 import Hud26
from agent.vision26 import AGE_STABLE26, COLS26, ROWS26, Vision26, _police26

IMAGES28 = 20                    # frames per second of the game
CHOSES28 = 40                    # things handed to a controller, the player first, then the largest
FIXE28 = 100                     # frames in a row without a move: static (5 s)
VIF28 = 10.                      # grid units per second from which a thing is moving
RARE28 = 3                       # a still thing is salient when at most this many things look like it
ZONES28 = 8                      # changed zones handed over, the largest first
HUD_FENETRE28 = 3.               # seconds a counter's change stays in hud_delta()
FAMILLES28 = (("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"), ("a", "d", "w", "s"))
ETALON_MIN28 = 2                 # keys of one family proven to go another way before any is translated: a
                                 # permutation that is not the identity moves two keys at least (measured: every
                                 # false proof of Phase 26 on a game with plain keys named one key alone)
ETALON_ACCORD28 = 8              # lone pushes of a translated key watched ...
ETALON_SEUIL28 = .5              # ... and the share that must go the proven way, or the family is withdrawn
SONDE_ETALON_MS28 = 400          # a suspected family is probed: each key not proven yet, alone, for this long
                                 # (a proof asks six pushes of the key alone: eight frames give them at once) ...
SONDES_ETALON28 = 3              # ... at most this many times a game ...
SONDE_ETALON_S28 = 4.            # ... this many seconds apart (the proofs of one probe need 1.6 s to settle)
SONDE_VAINE_S28 = 30.            # ... and this many after a probe that proved no key
ECHO_JOKER28 = .15               # share of the cells that may be animated; beyond, the screen is live
ECHO_OISIF28 = 50                # frames after the last input before a change counts as animation (2.5 s)
ECHO_ANIME28 = 3                 # such changes of one cell, at three observations, before it becomes a joker
ECHO_POSE28 = 3                  # frames after an input took effect before its result is read
ECHO_STERILE28 = 2               # times a command did nothing from one screen before it is refused there
MARQUE_MORTE_S28 = 15.           # seconds a mark whose click did nothing is left out
MARQUE_MIN28 = 12                # grid units under which a box is a sliver, not something to click
MARQUE_MAX28 = (450, 350)        # grid units (wide, high) over which a box is scenery, not a button
MARQUES_CALME28 = .05            # share of the cells that may move on a screen whose boxes are numbered
                                 # (measured: 2 to 3 % behind an open shop panel, 8 % in an arcade game)
MARQUE_PAREIL28 = .2             # two boxes are alike when width and height differ by less than this share
MARQUE_ALIGNE28 = 25             # ... and in a row or a column when their centres differ by less than this
MARQUES_MAX28 = 10               # marks drawn at most
MARQUE28 = re.compile(r"(?i)\b(click|rclick|clicks|move)[ \t]*(?:#[ \t]*|\[[ \t]*#?[ \t]*)(\d{1,2})(?:[ \t]*\])?")


# ---- every frame through the hot lane ----

class Perception28:
    """The Phase 26 hot lane and causal matrix, run on every frame of a game by an agent that is not Phase 26."""

    def __init__(self, largeur, hauteur, hud=False, lecteur=None):
        self.vision = Vision26(largeur, hauteur)
        self.chrono = Chronologie26()
        self.causal = Causal26(self.vision.mapper.reduction, self.chrono)
        self.rotation = Rotation26()
        self.hud = Hud26(self.vision.mapper, lecteur) if hud else None
        self.frame_vue = None
        self.cpu_ms = deque(maxlen=40000)                    # one entry per frame
        self.cellules = np.zeros((ROWS26, COLS26), bool)     # cells that changed over the last decision
        self.rupture, self.camera = False, None
        self.avatar_t = None
        self.decisions = self.avec_joueur = 0
        self.evenements = deque(maxlen=32)                   # (time, kind, label, before, after) read off the HUD
        self.positions, self.vitesses = {}, {}               # track -> (x, y, time) at the last decision; its speed
        self.compte = Counter()

    def envoyer(self, action):
        """Every action the agent returns: the timeline of the keys is rebuilt from them."""
        self.chrono.envoyer(action)

    def reprendre(self):
        """The game comes back from another agent: positions are void, what the keys do stays."""
        self.causal.purger()
        self.vision.avatar = None
        self.frame_vue = None
        self.chrono.attente = None
        self.positions, self.vitesses = {}, {}

    def voir(self, obs, t, actif=False):
        """One decision: the frames since the last one. Returns the events read off the HUD since."""
        retour = getattr(obs, "last_action", None) or {}
        frame = getattr(obs, "frame", None)
        frame = int(frame) if isinstance(frame, (int, float)) else int(round(t*IMAGES28))
        self.chrono.confirmer(retour, frame)
        nouvelles = [(float(ft), jpg) for ft, jpg in (getattr(obs, "frames", None) or ())
                     if self.vision.t is None or float(ft) > self.vision.t+1e-6][-4:]
        if not nouvelles or nouvelles[-1][0] < t-1e-6:
            nouvelles.append((t, obs.image))
        cellules = np.zeros((ROWS26, COLS26), bool)
        rupture, camera, hud = False, None, 0
        for ft, jpg in nouvelles:
            f = int(round(ft*IMAGES28))
            self.vision.touches_tenues = bool(self.chrono.etat(f-1) & AXES26.keys())
            scene = self.vision.voir(jpg, ft)
            self.cpu_ms.append(scene.cpu_ms)
            if self.frame_vue is not None and scene.connue and f > self.frame_vue:
                self.causal.observer(self.vision.suivi.pistes, self.frame_vue, f, scene.camera)
                avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
                if avatar is not None and not avatar.perdu:
                    self.rotation.observer(avatar.vx, avatar.vy,
                                           self.chrono.usage(self.frame_vue, f, self.causal.delai))
            self.frame_vue = f
            if scene.connue:
                cellules |= self.vision.cellules
                hud = max(hud, scene.hud_cells)
            rupture = rupture or scene.rupture
            camera = scene.camera if scene.camera is not None else camera
        self.causal.rotation = self.rotation.prouvee
        self.vision.avatar = self.causal.juger(self.vision.suivi.pistes, t)
        if self.vision.avatar is not None and self.avatar_t is None:
            self.avatar_t = t
        # speeds over the whole decision (the frames since the last one): the tracker's own are per frame, and a
        # thing that advances by less than a pixel a frame reads as stopped every other frame
        vitesses = {}
        for p in self.vision.suivi.pistes:
            avant = self.positions.get(p.id)
            if avant is not None and not p.perdu and p.age >= 5 and 0. < t-avant[2] <= .6:
                vitesses[p.id] = ((p.x-avant[0])/(t-avant[2]), (p.y-avant[1])/(t-avant[2]))
        self.positions = {p.id: (p.x, p.y, t) for p in self.vision.suivi.pistes if not p.perdu}
        self.vitesses = vitesses
        self.cellules, self.rupture, self.camera = cellules, rupture, camera
        self.decisions += 1
        self.avec_joueur += int(self.vision.avatar is not None)
        return self._lire_hud(obs, t, hud, rupture, actif)

    def _lire_hud(self, obs, t, hud, rupture, actif):
        if self.hud is None:
            return []
        lus = [(t, *evenement) for evenement in self.hud.recevoir()]
        self.evenements.extend(lus)
        if self.hud.du(t, hud, modale=rupture):
            lignes = self.vision.lignes() if self.vision.calme_s >= .6 else []
            if self.hud.poster(obs.image, lignes, t, actif, self.vision.regions_hud()):
                self.compte["lectures_hud"] += 1
        return lus

    # -- plain data
    def joueur(self):
        return self.vision.piste(self.vision.avatar) if self.vision.avatar is not None else None

    def _grille(self, cadre):
        """(x0, y0, grid units per native pixel in x, in y) of the agent's 0-999 grid over `cadre`."""
        m = self.vision.mapper
        x0, y0, x1, y1 = cadre or (0, 0, m.largeur, m.hauteur)
        return x0, y0, 999./max(1, x1-x0-1), 999./max(1, y1-y0-1)

    def zones(self, cadre):
        """The zones that changed over the last decision, as [x, y, w, h, cells] on the grid, largest first."""
        if not self.cellules.any():
            return []
        x0, y0, sx, sy = self._grille(cadre)
        rx0, ry0, rx1, ry1 = self.vision.mapper.roi
        pas_x, pas_y = (rx1-rx0)/COLS26, (ry1-ry0)/ROWS26
        vus, zones = np.zeros_like(self.cellules), []
        for r, c in zip(*np.nonzero(self.cellules)):
            if vus[r, c]:
                continue
            pile, r0, c0, r1, c1, n = [(int(r), int(c))], ROWS26, COLS26, 0, 0, 0
            vus[r, c] = True
            while pile:
                a, b = pile.pop()
                r0, c0, r1, c1, n = min(r0, a), min(c0, b), max(r1, a+1), max(c1, b+1), n+1
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    v, w = a+da, b+db
                    if 0 <= v < ROWS26 and 0 <= w < COLS26 and self.cellules[v, w] and not vus[v, w]:
                        vus[v, w] = True
                        pile.append((v, w))
            gx0, gy0 = (rx0+c0*pas_x-x0)*sx, (ry0+r0*pas_y-y0)*sy
            gx1, gy1 = (rx0+c1*pas_x-x0)*sx, (ry0+r1*pas_y-y0)*sy
            zones.append([int(max(0, min(999, round((gx0+gx1)/2)))), int(max(0, min(999, round((gy0+gy1)/2)))),
                          int(max(1, round(gx1-gx0))), int(max(1, round(gy1-gy0))), n])
        zones.sort(key=lambda z: -z[4])
        return zones[:ZONES28]

    def hud_delta(self, t):
        """What the counters read off the HUD did over the last seconds."""
        score = sum(apres-avant for quand, genre, _, avant, apres in self.evenements
                    if t-quand <= HUD_FENETRE28 and genre == "+SCORE")
        vies = sum(apres-avant for quand, genre, _, avant, apres in self.evenements
                   if t-quand <= HUD_FENETRE28 and genre in ("-LIFE", "+LIFE"))
        return {"score": float(score), "lives": float(vies),
                "known": bool(self.hud is not None and self.hud.compteurs)}

    def etat(self, cadre, t, echo=None):
        """Plain data for a controller: every thing as a flat row on the agent's grid (the player's row
        named), the camera's speed, the changed zones, the HUD's changes, the verified commands."""
        m = self.vision.mapper
        x0, y0, sx, sy = self._grille(cadre)
        k = m.reduction
        pistes = [p for p in self.vision.suivi.pistes if p.age >= AGE_STABLE26 and p.perdu <= 2 and not p.decor]
        effectif = Counter(p.espece for p in pistes if not p.texte)
        lignes, moi = [], None
        for p in sorted(pistes, key=lambda p: (p.id != self.vision.avatar, -p.aire)):
            nx, ny = m.analyse_vers_natif(p.x, p.y)
            gx, gy = (nx-x0)*sx, (ny-y0)*sy
            if not (-20. <= gx <= 1019. and -20. <= gy <= 1019.):
                continue                                     # outside the game area the commands address
            if p.id == self.vision.avatar:
                moi = len(lignes)
            vx, vy = self.vitesses.get(p.id, (p.vx, p.vy))
            lignes.append([int(max(0, min(999, round(gx)))), int(max(0, min(999, round(gy)))),
                           int(max(1, round(p.l*k*sx))), int(max(1, round(p.h*k*sy))),
                           int(max(1, round(p.aire*k*k*sx*sy))), int(p.rgb[0]), int(p.rgb[1]), int(p.rgb[2]),
                           round(float(vx)*k*sx, 1), round(float(vy)*k*sy, 1), int(p.immobile >= FIXE28),
                           int(bool(p.texte)), int(p.id), int(effectif.get(p.espece, 1))])
            if len(lignes) == CHOSES28:
                break
        defile = [0., 0.]
        if self.camera is not None:
            defile = [round(float(self.camera[0])*IMAGES28*k*sx, 1), round(float(self.camera[1])*IMAGES28*k*sy, 1)]
        return {"choses": lignes, "moi": moi, "t": 0., "defile": defile, "zones": self.zones(cadre),
                "hud": self.hud_delta(t), "echo": dict(echo or {}), "echo_actif": echo is not None}

    def decrire(self, etat, t):
        """THINGS: what a controller can ask for, in words the coach can copy colours from."""
        choses = etat["choses"]
        lignes = []
        if etat["moi"] is not None:
            c = choses[etat["moi"]]
            extra = " (it turns and thrusts)" if self.causal.rotation else ""
            if self.causal.preuves:                          # keys pressed alone moved it, each its own way
                lignes.append(f"  YOU: the rgb({c[5]}, {c[6]}, {c[7]}) thing at {c[0]},{c[1]}: {len(self.causal.preuves)} "
                              f"direction key(s) pressed alone moved it{extra}. s.player() returns it.")
            else:
                lignes.append(f"  YOU (measured, check it on the screenshot): the rgb({c[5]}, {c[6]}, {c[7]}) thing at "
                              f"{c[0]},{c[1]} moved as your direction keys were pressed{extra}. s.player() returns "
                              "it; if that thing is not the player (a chaser, a label), find the player by colour "
                              "instead.")
        else:
            lignes.append("  YOU: not identified (no thing has followed the direction keys yet): s.player() is None; "
                          "find the player by colour, or press and release different direction keys.")
        groupes = {}
        for i, c in enumerate(choses):
            if c[11] or i == etat["moi"]:
                continue
            g = groupes.setdefault((c[5] >> 5, c[6] >> 5, c[7] >> 5), {"rgb": c[5:8], "n": 0, "mobiles": 0, "fixes": 0,
                                                                     "aire": 0, "ou": c[:2]})
            g["n"] += 1
            g["aire"] += c[4]
            g["mobiles"] += int(abs(c[8])+abs(c[9]) >= VIF28)
            g["fixes"] += int(c[10])
        for g in sorted(groupes.values(), key=lambda g: -g["aire"])[:8]:
            quoi = "static" if g["fixes"] == g["n"] else f"{g['mobiles']} moving" if g["mobiles"] else "still"
            ou = f", at {g['ou'][0]},{g['ou'][1]}" if g["n"] == 1 else ""
            lignes.append(f"  rgb({g['rgb'][0]}, {g['rgb'][1]}, {g['rgb'][2]}): {g['n']} thing(s), {quoi}{ou}")
        if not groupes and etat["moi"] is None:
            lignes.append("  nothing but background and text is seen in the game area.")
        if etat["zones"]:
            lignes.append("  changed in the last step: "+"; ".join(f"{z[2]}x{z[3]} at {z[0]},{z[1]}" for z in etat["zones"][:4]))
        if any(etat["defile"]):
            lignes.append(f"  the camera moves: s.scroll = ({etat['defile'][0]:.0f}, {etat['defile'][1]:.0f}) per second")
        if self.hud is not None and self.hud.compteurs:
            delta = etat["hud"]
            lignes.append(f"  HUD read by code: {self.hud.texte()} (last {HUD_FENETRE28:.0f} s: score {delta['score']:+g}, "
                          f"lives {delta['lives']:+g})")
        return "THINGS measured in the game area (0-999 grid):\n"+"\n".join(lignes)

    def bilan(self):
        cpu = sorted(self.cpu_ms)
        return {"images": len(cpu), "cpu_ms_p50": cpu[len(cpu)//2] if cpu else None,
                "cpu_ms_p95": cpu[min(len(cpu)-1, int(.95*len(cpu)))] if cpu else None,
                "joueur_t": self.avatar_t, "joueur_suivi": self.vision.avatar is not None,
                "part_joueur": self.avec_joueur/self.decisions if self.decisions else 0.,
                "rotation": bool(self.causal.rotation), "retard_images": round(float(self.causal.retard), 2),
                "preuves": {k: list(v) for k, v in self.causal.preuves.items()},
                "hud": None if self.hud is None else {"lectures": self.hud.lectures, "compteurs": self.hud.texte(),
                                                      "evenements": len(self.evenements)}}

    def fermer(self, delai=1.):
        if self.hud is not None:
            self.hud.fermer(delai)


# ---- keys that do not do what their names say ----

class Etalon28:
    """Which key to press so that the player goes where a key's name says.

    Phase 26 translated a key as soon as that key alone was proven to go another way; on games with plain
    keys it sometimes proved one (a platform that carries the player, a wall that deflects it). A set of keys
    is a permutation of the directions: when it is not the identity, two keys at least are displaced. So
    nothing is translated before two keys of one family are proven to go another way, each to a direction of
    its own; and a family whose translated keys then stop going the proven way is withdrawn for the game."""

    def __init__(self):
        self.tables = {}                                     # family -> {direction wanted: key to press}
        self.devinees = {}                                   # family -> directions whose key is not proven yet
        self.retirees = set()
        self.accords = {}                                    # translated key -> its last lone pushes, True = as proven
        self.vu_f = -1
        self.sondes, self.sonde_t, self.sonde_preuves = Counter(), -1e9, -1
        self.verifiee = False                                # the keys were pressed alone once the player was named
        self.compte = Counter()

    def juger(self, causal):
        """Read the proofs of the causal matrix; returns True when a table changed."""
        change = False
        for i, famille in enumerate(FAMILLES28):
            if i in self.retirees:
                continue
            preuves = {k: causal.preuves[k] for k in famille if k in causal.preuves}
            anormales = [k for k, s in preuves.items() if s != AXES26[k]]
            if len(anormales) < ETALON_MIN28 or len(set(preuves.values())) != len(preuves):
                if i in self.tables and len(set(preuves.values())) != len(preuves):
                    self._retirer(i, "contradiction")
                    change = True
                continue
            # a table opens only while the keys explain the player, and never on a ship that turns. Once open
            # it is not closed by the turning test (measured: a player whose keys are permuted looks like a
            # turning ship to it); what closes it is the player's own pushes, watched below
            if i not in self.tables and (causal.rotation or causal.jugement is None
                                         or causal.jugement.r2 < R2_INVERSION26):
                continue
            table = {s: k for k, s in preuves.items()}
            # the directions no key is proven for yet: the key of that name when it is still unproven, else
            # one of the keys left. A guess is played so that it gets measured, and is replaced by its proof
            libres = [k for k in famille if k not in preuves]
            devinees = [s for s in NOMS_SENS26 if s not in table]
            for s in list(devinees):
                nominale = next(k for k in famille if AXES26[k] == s)
                if nominale in libres:
                    table[s] = nominale
                    libres.remove(nominale)
            for s in devinees:
                if s not in table and libres:
                    table[s] = libres.pop(0)
            if table != self.tables.get(i):
                if i not in self.tables:
                    self.compte["familles"] += 1
                self.tables[i], self.devinees[i] = table, set(devinees)
                change = True
        return change

    def _retirer(self, famille, raison):
        self.tables.pop(famille, None)
        self.devinees.pop(famille, None)
        self.retirees.add(famille)
        self.compte["retraits"] += 1
        self.compte["retrait_"+raison] += 1

    def surveiller(self, causal, chrono):
        """Watch the lone pushes of the translated keys: a proof that the player's next moves contradict is
        not a proof."""
        lignes = causal.echantillons.get(causal.avatar, ()) if causal.avatar is not None else ()
        for f0, f1, dx, dy, camera in lignes:
            if f1 <= self.vu_f:
                continue
            self.vu_f = f1
            usage = chrono.usage(f0, f1, causal.delai)
            if len(usage) != 1 or camera or math.hypot(dx, dy) < max(causal.seuil, .25*(f1-f0)):
                continue
            touche = next(iter(usage))
            if usage[touche] < f1-f0 or chrono.usage(f0-2, f0, causal.delai) != {touche: 2}:
                continue                                     # the key had just changed: what moves is the last one's
            famille = next((i for i, f in enumerate(FAMILLES28) if touche in f), None)
            prouve = causal.preuves.get(touche)
            sens = sens26((dx, dy))
            if famille not in self.tables or prouve is None or sens is None:
                continue
            vus = self.accords.setdefault(touche, deque(maxlen=ETALON_ACCORD28))
            vus.append(sens == prouve)
            if len(vus) == ETALON_ACCORD28 and sum(vus) < ETALON_SEUIL28*len(vus):
                self._retirer(famille, "dementi")
                for k in FAMILLES28[famille]:
                    self.accords.pop(k, None)

    def sonde(self, causal, t, famille=None):
        """A program that presses each key of a family alone, or ''. Only the keys not proven yet are pressed,
        three times a game at most, while no table is open.

        It is due once as soon as the player is named, for the family the controls name (`famille`), when
        no key of it is proven: the pushes of play mix keys and prove nothing (measured with the model on
        the permuted-keys bench game: two keys held together that were opposite in truth cancelled, the
        player stood still for eighty seconds of a hundred and twenty and the table opened at the eightieth;
        on twenty web games, of twenty players named none had a proven key). 1.6 s, and the proofs it gives
        also say whether the thing named is the player at all.

        It is due again when one key is suspected (a proof, or three pushes measured, name another
        direction). A probe that proved no key is not tried again for thirty seconds: on web games with
        plain keys, a jump, gravity or a slope raised the suspicion in eleven of the fourteen games whose
        player was known, the probe proved nothing and came back twice within eight seconds."""
        if causal.avatar is None or causal.rotation or t-self.sonde_t < SONDE_ETALON_S28:
            return ""
        if len(causal.preuves) <= self.sonde_preuves and t-self.sonde_t < SONDE_VAINE_S28:
            return ""
        if (famille is not None and not self.verifiee and famille not in self.tables and famille not in self.retirees
                and not any(k in causal.preuves for k in FAMILLES28[famille])):
            self.verifiee = True
            self.sondes[famille] += 1
            self.sonde_t, self.sonde_preuves = t, len(causal.preuves)
            self.compte["sondes"] += 1
            self.compte["verifications"] += 1
            return "; ".join(f"hold {touche} {SONDE_ETALON_MS28}" for touche in FAMILLES28[famille])
        for i, famille in enumerate(FAMILLES28):
            if i in self.tables or i in self.retirees or self.sondes[i] >= SONDES_ETALON28:
                continue
            for k in famille:
                prouve = causal.preuves.get(k)
                mesure = sens26(causal.W.get(k, (0., 0.))) if causal.n.get(k, 0) >= 3 else None
                if (prouve is not None and prouve != AXES26[k]) or (prouve is None and mesure not in (None, AXES26[k])):
                    self.sondes[i] += 1
                    self.sonde_t, self.sonde_preuves = t, len(causal.preuves)
                    self.compte["sondes"] += 1
                    return "; ".join(f"hold {touche} {SONDE_ETALON_MS28}" for touche in famille
                                     if touche not in causal.preuves or len(causal.preuves) >= len(famille))
        return ""

    def physique(self, touche):
        """The key to press so that the player goes where `touche` says."""
        for i, famille in enumerate(FAMILLES28):
            if touche in famille and i in self.tables:
                return self.tables[i].get(AXES26[touche], touche)
        return touche

    def traduire(self, touches):
        physiques = tuple(dict.fromkeys(self.physique(k) for k in touches))
        if physiques != tuple(touches):
            self.compte["traductions"] += 1
        return physiques

    def texte(self):
        """What the model is told while a translation runs, or ''."""
        parties = []
        for i, table in sorted(self.tables.items()):
            inverse = {k: s for s, k in table.items() if s not in self.devinees.get(i, ())}
            parties += [f"{k} moves the player {NOMS_SENS26[s]}" for k, s in inverse.items() if s != AXES26[k]]
        if not parties:
            return ""
        return ("KEYS measured in this game: "+", ".join(parties)+". This is corrected for you: write the direction "
                "you want as if the keys were normal (hold ArrowLeft goes left), whatever the brief says about them.")

    def bilan(self):
        return {"tables": {str(i): {NOMS_SENS26[s]: k for s, k in t.items()} for i, t in self.tables.items()},
                "retirees": sorted(self.retirees), **dict(self.compte)}


# ---- a verified transition model of still screens ----

class Echo28:
    """What each command did, from each settled screen it was played on.

    A screen is settled at an observation when nothing changed outside the animated cells over the frames that
    came with it. Its signature is the frame's grey levels with those cells blanked: a clock, a blinking
    cursor, an idle animation are jokers that match anything. The game does not wait for the model: a command
    sent at one observation takes effect at a later frame, which the harness reports. So each command is
    judged by frame numbers: from the last observation taken before it took effect to the first one taken
    once it had played and before the next command took effect, both settled, with the state before known to
    hold the effect of the command before it. Anything else is left unjudged. Nothing changed, it led to a
    screen seen before, or it moved on. On a live screen (more than 15 % of the cells animated) the model
    stays empty and costs nothing."""

    def __init__(self):
        self.jokers = np.zeros((ROWS26, COLS26), bool)
        self.animees = np.zeros((ROWS26, COLS26), np.uint8)  # idle observations each cell was seen changing at
        self.boite = None
        self.etat = None                                     # signature of the screen settled on now, or None
        self.observations = deque(maxlen=16)                 # (frame, signature or None)
        self.commandes = deque()                             # [frame it took effect at, frames it lasts, command]
        self.envoyee = None                                  # (command, frames) sent at the last decision
        self.dernier = None                                  # (effect frame, frames, verdict or None) of the last judged
        self.dernier_effet = -10**9                          # frame the last command took effect at
        self.transitions = {}                                # (signature, command) -> [verdict, times, after]
        self.premieres = {}                                  # signature -> frame the game first settled on it
        self.vus = Counter()                                 # signature -> times the game settled on it
        self.vif = False
        self.compte = Counter()

    def _oublier(self):
        self.transitions, self.premieres, self.vus = {}, {}, Counter()
        self.observations.clear()
        self.commandes.clear()
        self.etat = self.dernier = None

    def _signature(self, gris, boite):
        x0, y0, x1, y1 = boite
        zone = (gris[y0:y1, x0:x1] >> 4).copy()
        if self.jokers.any():
            h, l = zone.shape
            ys, xs = np.linspace(0, h, ROWS26+1).astype(int), np.linspace(0, l, COLS26+1).astype(int)
            for r, c in zip(*np.nonzero(self.jokers)):
                zone[ys[r]:ys[r+1], xs[c]:xs[c+1]] = 255     # a joker: any value matches
        return zlib.crc32(zone.tobytes())

    def voir(self, perception, frame, effet=None):
        """One observation, taken at `frame`. `effet`: the frame the command sent at the last decision took
        effect at, when the harness says so."""
        vision = perception.vision
        boite = vision.mapper.roi_analyse()
        if boite != self.boite:
            self.jokers[:] = False
            self.animees[:] = 0
            self._oublier()
            self.boite = boite
        if self.envoyee is not None:                         # an input takes effect at a grid point after the
            commande, images = self.envoyee                  # observation it was decided on: no sooner than now
            self.envoyee = None
            debut = int(effet) if isinstance(effet, (int, float)) else int(frame)
            self.commandes.append([debut, images, commande])
            self.dernier_effet = debut
        cellules = perception.cellules
        if cellules.any() and not self.commandes and frame-self.dernier_effet >= ECHO_OISIF28:
            if (self.jokers | cellules).mean() <= ECHO_JOKER28:
                # a cell is animated once it has changed at three idle observations: one late effect of a
                # move (a door that opens, a foe that answers) does not blind the model to that cell
                self.animees[cellules] = np.minimum(self.animees[cellules], 250)+1
                nouveaux = (self.animees >= ECHO_ANIME28) & ~self.jokers
                if nouveaux.any():
                    self.jokers |= nouveaux
                    self.compte["jokers"] = int(self.jokers.sum())
                    self._oublier()                          # the signatures change with the mask
            elif not self.vif:
                self.vif = True
                self.compte["ecrans_vifs"] += 1
                self._oublier()
        pose = vision.gris is not None and not perception.rupture and not (cellules & ~self.jokers).any()
        signature = self._signature(vision.gris, boite) if pose else None
        if signature is not None:
            self.vif = False
            if signature != self.etat:
                self.vus[signature] += 1
                self.premieres.setdefault(signature, frame)
        self.etat = signature
        self.observations.append((frame, signature))
        self._juger(frame)

    def _juger(self, frame):
        while self.commandes:
            debut, images, commande = self.commandes[0]
            suivante = self.commandes[1][0] if len(self.commandes) > 1 else None
            avant = next(((f, s) for f, s in reversed(self.observations) if f <= debut), None)
            apres = next(((f, s) for f, s in self.observations
                          if f >= debut+max(ECHO_POSE28, images) and s is not None), None)
            if apres is None and (suivante is None or frame <= suivante):
                if frame-debut > 80:                         # four seconds without a settled look at its result
                    self.commandes.popleft()
                    self.dernier = (debut, images, None)
                    continue
                return                                       # its result has not been seen yet
            self.commandes.popleft()
            verdict = None
            # the state before must hold the effect of the command before it: either that command had
            # played when the picture was taken, or it was verified to change nothing
            propre = self.dernier is None or self.dernier[2] == "none" or (
                avant is not None and avant[0] >= self.dernier[0]+max(ECHO_POSE28, self.dernier[1]))
            if (avant is not None and avant[1] is not None and apres is not None and propre
                    and (suivante is None or apres[0] <= suivante)):
                verdict = ("none" if apres[1] == avant[1] else
                           "back" if self.premieres.get(apres[1], debut) < debut else "moved")
                ancien = self.transitions.get((avant[1], commande))
                fois = ancien[1]+1 if ancien is not None and ancien[0] == verdict else 1
                self.transitions[(avant[1], commande)] = [verdict, fois, apres[1]]
                self.compte["verdicts_"+verdict] += 1
                if len(self.transitions) > 4000:
                    self._oublier()
                    return
            else:
                self.compte["non_juges"] += 1
            self.dernier = (debut, images, verdict)

    def jouer(self, commande, images=0):
        """A command leaves for the game: `images` frames of timed inputs."""
        self.envoyee = (commande.lower(), int(images)) if commande else None

    def verdicts(self):
        """{command: 'none' | 'moved' | 'back'} of what was played from the screen settled on now."""
        if self.etat is None:
            return {}
        return {cmd: v[0] for (signature, cmd), v in self.transitions.items() if signature == self.etat}

    def _nul(self, commande, fois=1):
        v = self.transitions.get((self.etat, commande.lower()))
        return v is not None and v[0] == "none" and v[1] >= fois

    def sterile(self, commande):
        """This exact command did nothing from this exact screen, twice, and nothing that could change the
        screen is on its way."""
        if self.etat is None or not self._nul(commande, ECHO_STERILE28):
            return False
        en_route = [c for _, _, c in self.commandes]+([self.envoyee[0]] if self.envoyee is not None else [])
        return all(self._nul(c) for c in en_route)

    def essayee(self, commande):
        return self.etat is not None and (self.etat, commande.lower()) in self.transitions

    def texte(self):
        """TRANSITIONS: what the model is told about the screen it is looking at, or ''."""
        vus = self.verdicts()
        if not vus:
            return ""
        mots = {"none": "nothing", "moved": "changed the screen", "back": "led back to a screen seen before"}
        parties = [f"{cmd[:50]} -> {mots[v]}" for cmd, v in sorted(vus.items(), key=lambda x: x[1] != "none")[:8]]
        revu = self.vus.get(self.etat, 0)
        return ("TRANSITIONS verified from this exact screen"+(f" (seen {revu} times)" if revu > 1 else "")+": "
                + " | ".join(parties)+". Do not replay what did nothing; prefer what was not tried.")

    def bilan(self):
        return {"etats": len(self.vus), "transitions": len(self.transitions), "jokers": int(self.jokers.sum()),
                **dict(self.compte)}


# ---- the still boxes of a panel, numbered ----

def marques28(vision, cadre, mortes=()):
    """{k: {"xy": centre on the agent's grid, "boite": its box on that grid, "signature": ...}} of the
    contrasted still boxes and lines of text the hot lane sees, numbered in reading order. A sliver or a box
    as large as a scenery is not a thing to click: it is left out. So is a box that stands alone: the buttons
    of a menu, of a shop, of a tool bar come as a row or a column of like boxes (measured on real games: without
    this, every still thing of an arcade screen got a tag)."""
    m = vision.mapper
    x0, y0, x1, y1 = cadre or (0, 0, m.largeur, m.hauteur)
    sx, sy = 999./max(1, x1-x0-1), 999./max(1, y1-y0-1)
    exclues, sortie = set(), {}
    for _ in range(3):                                       # what is left out frees its place for the next box
        sortie, rejets = {}, set()
        for _, b, _, signature in vision.marques(exclues):
            (ax, ay), (bx, by) = m.analyse_vers_natif(b[0], b[1]), m.analyse_vers_natif(b[2], b[3])
            boite = ((ax-x0)*sx, (ay-y0)*sy, (bx-x0)*sx, (by-y0)*sy)
            cx, cy = (boite[0]+boite[2])/2, (boite[1]+boite[3])/2
            large, haut = boite[2]-boite[0], boite[3]-boite[1]
            bord = boite[0] <= 3. or boite[1] <= 3. or boite[2] >= 996. or boite[3] >= 996.
            if (not (0 <= cx <= 999 and 0 <= cy <= 999) or min(large, haut) < (2*MARQUE_MIN28 if bord else MARQUE_MIN28)
                    or large > MARQUE_MAX28[0] or haut > MARQUE_MAX28[1]):   # (a thin thing against the edge: a sliver)
                rejets.add(signature)
                continue
            sortie[len(sortie)+1] = {"xy": (int(round(cx)), int(round(cy))), "boite": boite, "signature": signature}
        if not rejets:
            break
        exclues |= rejets

    def pareilles(a, b):
        (la, ha), (lb, hb) = ((m["boite"][2]-m["boite"][0], m["boite"][3]-m["boite"][1]) for m in (a, b))
        return (abs(la-lb) <= MARQUE_PAREIL28*max(la, lb) and abs(ha-hb) <= MARQUE_PAREIL28*max(ha, hb)
                and (abs(a["xy"][0]-b["xy"][0]) <= MARQUE_ALIGNE28 or abs(a["xy"][1]-b["xy"][1]) <= MARQUE_ALIGNE28))

    # a row is read with its dead marks in it (a button that did nothing still has its neighbours), then the dead
    # ones are left undrawn
    rangees = [m for m in sortie.values() if any(pareilles(m, autre) for autre in sortie.values() if autre is not m)]
    vives = [m for m in rangees if m["signature"] not in mortes]
    return {k: m for k, m in enumerate(vives[:MARQUES_MAX28], 1)} if len(rangees) >= 2 else {}


def marquer28(vue, marques):
    """A copy of the picture shown to the model with a yellow [k] beside each mark and a thin frame around it."""
    if not marques:
        return vue
    fond = vue.convert("RGBA")
    l, h = fond.size
    calque = Image.new("RGBA", fond.size, (0, 0, 0, 0))
    net = ImageDraw.Draw(calque)
    corps = max(11, min(l, h)//34)
    police = _police26(corps)
    for k, marque in sorted(marques.items()):
        x0, y0, x1, y1 = (v*(cote-1)/999. for v, cote in zip(marque["boite"], (l, h, l, h)))
        net.rectangle([x0, y0, x1, y1], outline=(255, 255, 0, 150), width=1)
        texte = f"[{k}]"
        largeur, hauteur = corps*.62*len(texte)+3, corps+2
        x = max(0, min(l-largeur, x0))
        y = y0-hauteur-1 if y0-hauteur-1 >= 0 else min(h-hauteur, y1+1)
        net.rectangle([x, y, x+largeur, y+hauteur], fill=(0, 0, 0, 215))
        net.text((x+2, y), texte, fill=(255, 255, 0, 255), font=police)
    return Image.alpha_composite(fond, calque).convert("RGB")


def resoudre28(texte, marques):
    """A reply with its marks turned into coordinates: (text, signatures of the marks named, unknown marks).
    'click #3' and 'click [3]' become 'click X Y'; a command that names a mark that is not shown is dropped."""
    nommees, inconnues = [], 0

    def remplacer(trouve):
        nonlocal inconnues
        marque = marques.get(int(trouve.group(2)))
        if marque is None:
            inconnues += 1
            return "wait 0"
        nommees.append(marque["signature"])
        return f"{trouve.group(1)} {marque['xy'][0]} {marque['xy'][1]}"

    return MARQUE28.sub(remplacer, texte or ""), nommees, inconnues


def texte_marques28(marques):
    return ("MARKS: the yellow [k] tags are drawn by code beside the buttons and labels of this screen: "
            + "; ".join(f"[{k}] at {m['xy'][0]},{m['xy'][1]}" for k, m in sorted(marques.items()))
            + ". To click one write click #k (code clicks its exact centre); use coordinates for anything without a tag.")


# ---- the controllers' interpreter, with the measured API ----

CONSIGNE28 = """
Fast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): your replies come every few seconds and the player's every half second, too slow to react. There, write CODE: a Python controller that is called at every decision point (every 0.2 s) between your replies and plays from what code measures on every frame of the game. control(s) returns one line of commands (as above, 0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state at every call: keys, pointer and fire together (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).
  s.player() -> the thing that moved as your direction keys were pressed, measured from your own inputs (THINGS says where it is: check it on the screenshot, a chaser can be taken for the player), else None: then find it by colour
  s.moving() -> the moving things, nearest to the player first (never the player, never text)
  s.salient() -> the still things that are rare on screen (pickups, exits, switches, targets), nearest first
  s.find((r, g, b), tol=40) -> every thing of that colour (the colours are listed under COLOURS)
  a thing has x, y (centre), w, h, area, rgb, vx, vy (speed per second on the grid), static (has not moved for 5 s), kind ('thing' or 'text')
  s.diff_zones() -> the zones that changed during the last step, largest first, each with x, y, w, h: what just appeared, moved or flashed
  s.hud_delta() -> {'score': change of the score read on the HUD over the last 3 s, 'lives': change of the lives, 'known': a counter is read}
  s.scroll -> (vx, vy) of the whole view when the camera moves
  s.echo(cmd) -> on a still screen (puzzles, boards): what this exact command did the last time it was played from this exact screen: 'none' (nothing: do not play it), 'moved', 'back' (it led to a screen already seen), 'new' (never played here), '' when the screen is not still
  s.nearest(things, x, y) or s.nearest(things, thing);  s.dist(a, b);  s.mem -> a dict kept between calls;  s.t -> seconds running;  s.log -> the last facts of this game's journal as [seconds, kind, text, value] rows;  math
s.player() is None until your own direction keys have moved the player: a controller that waits for it without pressing a direction never gets it. Until then press the direction keys one after the other, as the example does, or find the player by colour. Take colours from the COLOURS list (approximate: tol 30-60). No imports, no while loops; keep it short. CONTROLLER shows what the recent calls found and sent: fix a query that finds nothing. Example (keep away from the nearest moving thing, go to the nearest rare still thing, fire all the time):
def control(s):
    p = s.player()
    foes = s.moving()
    if not p:
        return 'hold ' + ('ArrowLeft', 'ArrowUp', 'ArrowRight', 'ArrowDown')[int(2*s.t) % 4]
    if foes and s.dist(p, foes[0]) < 160:
        f = foes[0]
        side = 'ArrowLeft' if f.x > p.x else 'ArrowRight'
        up = 'ArrowUp' if f.y > p.y else 'ArrowDown'
        return f'hold {side}+{up}+Space'
    goal = s.nearest(s.salient(), p)
    if goal and abs(goal.x-p.x) > 20:
        return 'hold ' + ('ArrowRight' if goal.x > p.x else 'ArrowLeft') + '+Space'
    return 'hold Space'
Plain Python only: no imports, no while, no classes, no type(), no isinstance(), no try; a version that uses them is refused and CONTROLLER tells you why. A new version is tested before it acts (replayed on the last five seconds, then five seconds beside the play) while the one already running keeps playing; every new version starts that test again, so say CODE: keep unless the code must change (keep also resumes a controller paused by a menu or a new screen). CODE: none stops it. Menus, idle / clicker and management games: CODE: none. A puzzle or a board whose moves are key presses may be explored by a controller that asks s.echo before each move.
"""
_ATTRIBUTS28 = _ATTRIBUTS27 | frozenset(("player", "salient", "diff_zones", "hud_delta", "scroll", "echo", "area",
                                         "kind", "same", "id", "remove", "reverse", "copy", "clear", "rstrip", "lstrip",
                                         "replace"))
# lambda is accepted: its body goes through the same checks as any other line (names, attributes, texts), it
# gives no reach of its own, and the coach writes sorted(..., key=lambda ...) by habit (measured over the
# episodes of this phase: the refusals named Lambda before anything else, each one a coach turn lost)
_INTERDITS28 = tuple(genre for genre in _INTERDITS27 if genre is not ast.Lambda)


def valider28(source):
    """Raise ValueError unless `source` is a short module of plain functions with `control(s)` among them: the
    Phase 27 check, with the names of this phase's measures allowed."""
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
        if isinstance(noeud, _INTERDITS28):
            raise ValueError(f"not allowed: {type(noeud).__name__}")
        if isinstance(noeud, ast.Attribute) and noeud.attr not in _ATTRIBUTS28:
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


def etiqueter28(texte):
    """The coach's reply with its CODE label put back when a controller was written without it. Measured on
    the duel of this phase: 9 controllers of 111 came as a fenced block right after ACT, with no `CODE:` line,
    six of them in one game whose coach kept the habit - the reader found no CODE field and the game was
    played without any controller. Only a fenced block that defines control(s) is labelled."""
    texte = texte or ""
    if _CODE27.search(texte) is not None:
        return texte
    for bloc in _BLOC27.finditer(texte):
        if re.search(r"^def control\(", bloc.group(1), re.M):
            return texte[:bloc.start()]+"CODE:\n"+texte[bloc.start():]
    return texte


ENFANT28 = r'''
import json, math, sys
try:
    import resource
    limite = int(sys.argv[1])*1024*1024
    resource.setrlimit(resource.RLIMIT_AS, (limite, limite))
    print(json.dumps({"pret": True, "rlimit": limite}), flush=True)
except Exception as erreur:
    print(json.dumps({"pret": True, "rlimit": None, "raison": type(erreur).__name__}), flush=True)

class Chose:
    __slots__ = ("x", "y", "w", "h", "n", "area", "rgb", "vx", "vy", "static", "kind", "id", "same")
    def __init__(self, d):
        self.x, self.y, self.w, self.h, self.n, self.area = d[0], d[1], d[2], d[3], d[4], d[4]
        self.rgb, self.vx, self.vy, self.static = (d[5], d[6], d[7]), d[8], d[9], bool(d[10])
        self.kind = "text" if len(d) > 11 and d[11] else "thing"
        self.id = d[12] if len(d) > 12 else 0
        self.same = d[13] if len(d) > 13 else 1
    def __repr__(self):
        return "thing(%d,%d %dx%d rgb%s)" % (self.x, self.y, self.w, self.h, self.rgb)

class Zone:
    __slots__ = ("x", "y", "w", "h", "n")
    def __init__(self, d):
        self.x, self.y, self.w, self.h, self.n = d[0], d[1], d[2], d[3], d[4]
    def __repr__(self):
        return "zone(%d,%d %dx%d)" % (self.x, self.y, self.w, self.h)

class Etat:
    def __init__(self, etat, mem, trace):
        self._choses = [Chose(d) for d in etat["choses"]]
        self._couleurs = [Chose(d) for d in etat["couleurs"]] if etat.get("couleurs") is not None else self._choses
        self.me = self._choses[etat["moi"]] if etat.get("moi") is not None else None
        self.mem, self.t, self._trace, self.log = mem, etat["t"], trace, etat.get("journal") or []
        defile = etat.get("defile") or (0., 0.)
        self.scroll = (defile[0], defile[1])
        self._zones = [Zone(z) for z in etat.get("zones") or ()]
        self._hud = etat.get("hud") or {"score": 0., "lives": 0., "known": False}
        self._echo, self._echo_actif = etat.get("echo") or {}, bool(etat.get("echo_actif"))
    def _centre(self):
        return (self.me.x, self.me.y) if self.me is not None else (500, 500)
    def player(self):
        self._trace.append(["player", None, int(self.me is not None)])
        return self.me
    def find(self, rgb, tol=40):
        r, g, b = rgb
        trouve = [c for c in self._couleurs if max(abs(c.rgb[0]-r), abs(c.rgb[1]-g), abs(c.rgb[2]-b)) <= tol]
        self._trace.append(["find", [int(r), int(g), int(b)], len(trouve)])
        return trouve
    def moving(self):
        cx, cy = self._centre()
        trouve = sorted((c for c in self._choses if c is not self.me and c.kind == "thing" and not c.static
                         and (abs(c.vx)+abs(c.vy)) >= 10), key=lambda c: (c.x-cx)**2+(c.y-cy)**2)
        self._trace.append(["moving", None, len(trouve)])
        return trouve
    def salient(self):
        cx, cy = self._centre()
        trouve = sorted((c for c in self._choses if c is not self.me and c.kind == "thing"
                         and (abs(c.vx)+abs(c.vy)) < 10 and c.same <= 3),
                        key=lambda c: (c.same, (c.x-cx)**2+(c.y-cy)**2))
        self._trace.append(["salient", None, len(trouve)])
        return trouve
    def diff_zones(self):
        self._trace.append(["diff_zones", None, len(self._zones)])
        return list(self._zones)
    def hud_delta(self):
        return dict(self._hud)
    def echo(self, cmd):
        cle = " ".join(str(cmd).replace(";", " ; ").split()).lower().replace(" ; ", "; ")
        verdict = self._echo.get(cle, "new" if self._echo_actif else "")
        self._trace.append(["echo", None, int(verdict == "none")])
        return verdict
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


class Bac28(Bac27):
    """The Phase 27 sandbox running this phase's interpreter: the same limits, the measured API."""

    def demarrer(self, attente=6.):
        self.fermer()
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", ENFANT28, str(self.memoire_mo)],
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


class Mesures28:
    """What Pilotage27 reads from its tracker, filled from the perception instead of a colour view."""

    def __init__(self):
        self.historique = deque(maxlen=REJEU27)
        self.moi, self.pistes = None, []
        self.description = "THINGS: nothing is measured yet."

    def decrire(self, t, n=9):
        return self.description


def fusion28(mesures, couleurs):
    """THINGS for the coach: what the hot lane measures (the player, the changed zones, the camera, the HUD),
    then the colours s.find() looks for, as the colour view names them."""
    lignes = [l for l in mesures.splitlines() if not l.startswith("  rgb(") and "nothing but background" not in l]
    vues = [l for l in couleurs.splitlines()[1:] if l.strip()]
    return "\n".join([*lignes, "COLOURS that s.find() looks for (colour: how many, what they do):",
                      *(vues or ["  no coloured thing is seen in the game area."])])


class Pilotage28(Pilotage27):
    """The life of the coach's controllers (replay, shadow, play, hand back: Phase 27's), on states measured
    by the hot lane and with this phase's names allowed in the code.

    s.find() keeps searching the colour view of Phase 27. The hot lane follows shapes that move, and gives
    each the mean colour of its box: a small thing, a thing on a busy ground, comes out in a colour the
    coach does not see on the screenshot, or not at all (measured with the model on the dodging bench
    game: "s.find() with cyan colour fails to detect the player triangle", the controller working only
    from the hundredth second of a hundred and twenty; the coach noting a query that finds nothing in
    12 games of 38). The colour view is the one the Phase 27 controllers scored with; the measures are
    added to it."""

    def __init__(self, bac=None, lire=None):
        super().__init__(bac or Bac28())
        self.couleurs = self.suivi                           # Phase 27's colour view: what s.find() searches
        self.suivi = Mesures28()
        self.lire = lire                                     # t -> (state, description), given by the agent

    def voir(self, image, boite, t, commande, rupture=False):
        self.vue_avant, self.vue = self.vue, vue27(image, boite)
        try:
            etat, description = self.lire(t)
        except Exception as erreur:
            etat, description = {"choses": [], "moi": None, "t": 0.}, "THINGS: nothing is measured."
            self.compte["erreurs_suivi"] += 1
            self.note = f"tracker error: {type(erreur).__name__}"
        try:
            etat = {**etat, "couleurs": self.couleurs.voir(self.vue, t, commande, rupture)["choses"]}
            description = fusion28(description, self.couleurs.decrire(t))
        except Exception as erreur:
            self.compte["erreurs_suivi"] += 1
            self.note = f"tracker error: {type(erreur).__name__}"
        self.etat_vu = etat
        self.suivi.moi, self.suivi.pistes, self.suivi.description = etat.get("moi"), etat["choses"], description
        self.suivi.historique.append((t, etat))
        if rupture:
            self.immobile = 0

    def consigne(self, systeme):
        return systeme.replace("\nReply in exactly this format", CONSIGNE28+"\nReply in exactly this format")+(
            "\nCODE: none, keep, or a controller in a ```python block (fast real-time games, or a puzzle of key presses)")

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
            source = valider28(code)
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
