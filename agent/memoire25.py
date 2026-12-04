"""Bounded visual routes, verified local walls, room exits and strategist notes."""
from __future__ import annotations

from collections import Counter, deque
from math import isfinite

import numpy as np
import re

from agent.perception25 import CARDINALES25, NOMS_AXES25


class MemoireGrille25:
    def __init__(self):
        self.pos = (0, 0)
        self.visites = Counter({self.pos: 1})
        self.murs = set()

    def observer(self, touche, scene, sens=None):
        if not scene.connue or touche not in CARDINALES25:
            return
        if not scene.playfield_cells:
            self.murs.add((self.pos, touche))
            if len(self.murs) > 256:
                self.murs.remove(next(x for x in self.murs if x[0] != self.pos))
        elif scene.playfield_cells <= 16 and scene.isole is not None:
            dx, dy = sens or CARDINALES25[touche]
            x, y = self.pos
            self.pos = x+dx, y+dy
            self.visites[self.pos] += 1
            if len(self.visites) > 256:
                del self.visites[next(iter(self.visites))]

    def texte(self, directions):
        murs = [k for k in directions if (self.pos, k) in self.murs]
        x, y = self.pos
        visites = " ".join(f"{k}:{self.visites[x+CARDINALES25[k][0], y+CARDINALES25[k][1]]}" for k in directions)
        texte = f"RELATIVE CELL ({x},{y}); VISITED neighbors {visites}"
        return texte + ("; PROVEN WALLS HERE: " + ", ".join(murs) if murs else "")


class FileRoute25:
    def __init__(self):
        self.file = deque(maxlen=8)
        self.attente = None

    def abandonner(self):
        self.file.clear()
        self.attente = None

    def charger(self, route):
        self.file.extend(route)

    def prochain(self, t):
        op = self.file.popleft()
        self.attente = (t, op.touches[0])
        return op


class CarteSalles25:
    def __init__(self):
        self.noeuds = {}
        self.ici = None
        self.nouveau_t = 0.

    def enregistrer(self, image, direction, t):
        # Coarse color cells keep slightly moving foregrounds from inventing rooms.
        signature = tuple((np.asarray(image.convert("L").resize((16, 10))) >> 5).ravel())
        salle = next((k for k, v in self.noeuds.items()
                      if sum(x == y for x, y in zip(v["signature"], signature)) >= 140), None)
        if salle is None:
            if len(self.noeuds) == 32:
                return False
            salle = len(self.noeuds)+1
            self.noeuds[salle] = {"signature": signature, "visites": 0, "sorties": {}}
            self.nouveau_t = t
        if salle == self.ici:
            return False
        if self.ici is not None and direction in CARDINALES25:
            self.noeuds[self.ici]["sorties"][NOMS_AXES25[CARDINALES25[direction]]] = salle
        self.ici = salle
        self.noeuds[salle]["visites"] += 1
        return True

    def texte(self):
        if len(self.noeuds) <= 1 or self.ici is None:
            return ""
        salle = self.noeuds[self.ici]
        sorties = salle["sorties"]
        connus = ", ".join(f"{k}->R{v}" for k, v in sorties.items()) or "none"
        reste = ", ".join(k for k in NOMS_AXES25.values() if k not in sorties) or "none"
        return f"ROOM R{self.ici} (visits: {salle['visites']}): tried {connus}; UNTRIED exits: {reste}"


CHAMPS25 = ("STATE", "HUD", "SCORING", "PHASE", "NEVER_DO", "PLAN", "TEST")
LECTURE25 = re.compile(r"^[ \t]*(" + "|".join(CHAMPS25) + r")[ \t]*:[ \t]*(.*)$", re.I | re.M)
VIDE25 = {"none", "n/a", "unknown", "?", "-", "nothing"}
GABARIT25 = re.compile(r"how (?:points|score) (?:actually )?increase|exact visible score|"
                       r"concrete (?:steps|subgoal)|up to 260 chars|step x/y|"
                       r"expected observable result|observed causes of death|exact short dsl|\bmenu\|playing\|over\b", re.I)
SCORE25 = re.compile(r"\bscore\s*(?::|=|is)?\s*(-?\d+(?:[,.]\d+)*)\b", re.I)


def reponse_finale25(message):
    texte = str(message.get("content") or "")
    if not texte.strip():
        pensee = str(message.get("reasoning_content") or "")
        texte = pensee if re.search(r"</think>", pensee, re.I) else ""
    if re.search(r"</think>", texte, re.I):
        texte = re.split(r"</think>", texte, flags=re.I)[-1]
    return "" if re.search(r"</?think\b", texte, re.I) else texte.strip()


def champs25(texte):
    valides = {}
    for champ, valeur in LECTURE25.findall(texte):
        champ, valeur = champ.upper(), valeur.strip().strip(chr(96))
        if (not valeur or valeur.lower() in VIDE25 or LECTURE25.match(valeur)
                or GABARIT25.search(valeur) or ("<" in valeur and ">" in valeur)):
            continue
        if champ == "STATE":
            valeur = valeur.lower()
            if valeur not in {"menu", "playing", "over"}:
                continue
        if len(valeur) <= (260 if champ == "PLAN" else 240):
            valides[champ] = valeur
    return valides


class Memoire25:
    def __init__(self):
        self.champs = {}
        self.score = None
        self.record = None
        self.gain_t = 0.

    def integrer(self, champs, t):
        for k, v in champs.items():
            if k != "STATE":
                self.champs[k] = v
        score = SCORE25.search(champs.get("HUD", ""))
        if score is not None:
            texte = score[1]
            nombre = None
            if re.fullmatch(r"-?\d{1,3}(,\d{3})+", texte):
                nombre = float(texte.replace(",", ""))
            elif texte.count(".")+texte.count(",") <= 1:
                nombre = float(texte.replace(",", "."))
            if nombre is not None and isfinite(nombre):
                if self.score is not None and nombre > self.score:
                    self.gain_t = t
                self.score = nombre
                self.record = nombre if self.record is None else max(self.record, nombre)

    def playbook(self):
        lignes, restant = [], 950
        for champ in ("PLAN", "PHASE", "HUD", "SCORING", "NEVER_DO", "TEST"):
            if champ in self.champs:
                ligne = f"{champ}: {self.champs[champ]}"
                if len(ligne)+1 <= restant:
                    lignes.append(ligne)
                    restant -= len(ligne)+1
        return "\n".join(lignes) or "No verified strategy yet."
