"""Phase 27: the lossless memory of one game.

Everything that happens in an episode is appended to one journal, one short symbolic line per fact, and never
rewritten: the programs played and what the screen did while they ran, the scores read, the scene breaks, the
games lost, the note written after each failure, the inputs that did nothing, the coach's replies. The coach
reads digests of it; code asks it questions (what never worked on this screen, when the score last rose, what
was being played before each loss). No model ever writes a summary into it, and nothing here knows a game.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import NamedTuple

import numpy as np
from PIL import Image

# one letter per kind of fact, so that a digest stays short and a script can filter on it
F_ACTION27, F_SCORE27, F_RUPTURE27, F_ECHEC27, F_NOTE27, F_COACH27 = "A", "S", "R", "E", "N", "C"
F_VAIN27, F_TOUR27, F_PILOTE27, F_GRILLE27, F_ERREUR27 = "V", "T", "P", "G", "X"
GENRES27 = {F_ACTION27: "program played -> screen change while it ran", F_SCORE27: "score read",
            F_RUPTURE27: "scene break (level, menu, game over)", F_ECHEC27: "run ended or life lost",
            F_NOTE27: "note after a failure", F_COACH27: "coach reply", F_VAIN27: "input that did nothing here",
            F_TOUR27: "coach move played in turns mode", F_PILOTE27: "controller event", F_GRILLE27: "tile walk event",
            F_ERREUR27: "error"}
NOTES27 = 3                      # failure notes shown in every later prompt of the game
NOTE_MAX27 = 200                 # characters kept of one failure note
DIFF_SEUIL27 = 24                # a pixel changed when one channel moved by more than this (0-255)
DIFF_MIN27 = .0005               # share of changed pixels under which the change picture says nothing
GARDE_AGE27 = 12.                # seconds of game time after which a coach command is too old to play
GARDE_SCENE27 = .008             # mean change (0..1) of the small screen beyond which the scene is another one
AUDIT_PARTS27 = (.25, .5, .75)   # shares of the game's time at which a stalled game is audited
AUDIT_CALME27 = 60.              # seconds without a higher score that make a game stalled
NOMBRE27 = re.compile(r"-?\d[\d,_ ]*(?:\.\d+)?")


class Fait27(NamedTuple):
    t: float
    genre: str
    texte: str
    valeur: float | None = None


def nombre27(texte):
    """The first number a score line shows ('$1,250' -> 1250.0, 'Level 3' -> 3.0), or None."""
    trouve = NOMBRE27.search(str(texte or ""))
    if not trouve:
        return None
    brut = re.sub(r"[,_ ]", "", trouve.group())
    try:
        return float(brut)
    except ValueError:
        return None


class Journal27:
    """Append-only: a fact is written once and stays. Every reading below is computed from the facts."""

    def __init__(self):
        self.faits = []
        self.compte = Counter()

    def ajouter(self, t, genre, texte, valeur=None):
        if genre not in GENRES27:
            raise ValueError(f"unknown kind of fact: {genre!r}")
        fait = Fait27(round(float(t), 2), genre, " ".join(str(texte).split())[:240],
                      None if valeur is None else float(valeur))
        self.faits.append(fait)
        self.compte[genre] += 1
        return fait

    def __len__(self):
        return len(self.faits)

    def choisir(self, genres=None, depuis=None, jusque=None):
        return [f for f in self.faits if (genres is None or f.genre in genres)
                and (depuis is None or f.t >= depuis) and (jusque is None or f.t <= jusque)]

    @staticmethod
    def ligne(fait):
        valeur = "" if fait.valeur is None else f" [{fait.valeur:g}]"
        return f"t={fait.t:.1f} {fait.genre} {fait.texte}{valeur}"

    def lignes(self, genres=None, depuis=None, n=None):
        faits = self.choisir(genres, depuis)
        return [self.ligne(f) for f in (faits if n is None else faits[-n:])]

    # ---- what code asks ----
    def scores(self):
        """(time, value) of every score read as a number, in order."""
        return [(f.t, f.valeur) for f in self.faits if f.genre == F_SCORE27 and f.valeur is not None]

    def meilleur(self):
        valeurs = [v for _, v in self.scores()]
        return max(valeurs) if valeurs else None

    def dernier_gain(self):
        """Time of the last reading that beat every earlier one; None when no score ever rose."""
        haut, quand = None, None
        for t, v in self.scores():
            if haut is None:
                haut = v
            elif v > haut:
                haut, quand = v, t
        return quand

    def progresse(self, t, fenetre):
        """A higher score was read within the last `fenetre` seconds."""
        quand = self.dernier_gain()
        return quand is not None and t-quand <= fenetre

    def stagne(self, t, fenetre=AUDIT_CALME27):
        """No higher score for `fenetre` seconds, a game that never showed one included."""
        debut = self.faits[0].t if self.faits else t
        quand = self.dernier_gain()
        return t-(debut if quand is None else quand) >= fenetre

    def sans_effet(self, cle=None):
        """Inputs that changed nothing, on one screen or on any."""
        return sorted({f.texte.split(" @ ")[0] for f in self.faits if f.genre == F_VAIN27
                       and (cle is None or f.texte.endswith(f" @ {cle}"))})

    def avant_echecs(self, fenetre=3., n=3):
        """For each of the last failures: when, and the programs that ran in the seconds before it."""
        sorties = []
        for echec in self.choisir((F_ECHEC27,))[-n:]:
            avant = [f.texte.split(" -> ")[0] for f in self.choisir((F_ACTION27, F_TOUR27), echec.t-fenetre, echec.t)]
            sorties.append((echec.t, echec.texte, avant[-4:]))
        return sorties

    def usage(self, n=6):
        """The programs played most, with how often the screen moved while they ran."""
        joues, vifs = Counter(), Counter()
        for f in self.choisir((F_ACTION27,)):
            cmd = f.texte.split(" -> ")[0]
            joues[cmd] += 1
            vifs[cmd] += int((f.valeur or 0.) > 0.)
        return [(cmd, k, vifs[cmd]) for cmd, k in joues.most_common(n)]

    def condense(self, t, limite=1800):
        """The digest an audit reads: computed, never written by a model."""
        lignes = [f"Journal of this game: {len(self.faits)} facts, "
                  + ", ".join(f"{self.compte[g]} {g}" for g in GENRES27 if self.compte[g])+"."]
        scores = self.scores()
        if scores:
            pas = max(1, len(scores)//8)
            lignes.append("Score over time: "+", ".join(f"{quand:.0f}s={v:g}" for quand, v in scores[::pas][-9:]))
            quand = self.dernier_gain()
            lignes.append("Best score "+f"{self.meilleur():g}"+(
                f", last rise at t={quand:.0f}s ({t-quand:.0f} s ago)." if quand is not None else ", it never rose."))
        else:
            lignes.append("No score was ever read as a number.")
        usage = self.usage()
        if usage:
            lignes.append("Programs played most (times played, times the screen moved): "
                          + " | ".join(f"{cmd[:50]} ({k}, {v})" for cmd, k, v in usage))
        morts = self.sans_effet()
        if morts:
            lignes.append("Inputs that did nothing: "+" | ".join(m[:50] for m in morts[:8]))
        for quand, texte, avant in self.avant_echecs():
            lignes.append(f"Failure at t={quand:.0f}s ({texte[:60]}), after: "+("; ".join(a[:40] for a in avant) or "no input"))
        notes = self.lignes((F_NOTE27,), n=NOTES27)
        if notes:
            lignes.append("Notes after failures: "+" | ".join(notes))
        sortie = "\n".join(lignes)
        return sortie[:limite]

    def etat(self, n=400):
        """Plain data for a sandboxed script: the last facts as [t, kind, text, value]."""
        return [[f.t, f.genre, f.texte, f.valeur] for f in self.faits[-n:]]


class Notes27:
    """One line after each failure: its cause and what to change. The last ones go into every prompt."""

    def __init__(self):
        self.lignes = []

    def noter(self, t, texte):
        texte = " ".join(str(texte).split())[:NOTE_MAX27]
        if not texte or texte.lower() in ("none", "?", "-", "n/a") or any(texte == l for _, l in self.lignes):
            return False
        self.lignes.append((float(t), texte))
        return True

    def texte(self, t):
        if not self.lignes:
            return ""
        return "\n".join(f"  [{max(0., t-quand):.0f} s ago] {ligne}" for quand, ligne in self.lignes[-NOTES27:])


def image_diff27(avant, apres):
    """The pixels that changed from one picture to the next in their own colours, everything else dark grey;
    None when the sizes differ or (almost) nothing changed."""
    a = np.asarray(avant.convert("RGB"), dtype=np.int16)
    b = np.asarray(apres.convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return None
    masque = np.abs(a-b).max(axis=2) > DIFF_SEUIL27
    if masque.mean() < DIFF_MIN27:
        return None
    sortie = (b.mean(axis=2, keepdims=True).repeat(3, axis=2)*.18+12).astype(np.uint8)
    sortie[masque] = b[masque].astype(np.uint8)
    return Image.fromarray(sortie)


def garde_coach27(conseil, t, cadre, reduit, sans_effet, journal=None, fenetre_gain=8.):
    """May this command of the coach play now? '' when it may, else the reason it is ignored.

    A command is advice about one screen at one time. It is ignored when it is spent, too old, written for
    another game area, written for a scene that has changed since, known to do nothing here, or when the
    player is scoring without it."""
    if conseil is None or not conseil.get("ops"):
        return "none"
    if conseil.get("pris"):
        return "spent"
    age = t-conseil["t"]
    if not 0. <= age <= GARDE_AGE27:
        return "stale"
    if conseil.get("cadre") != cadre:
        return "crop"
    avant = conseil.get("reduit")
    if avant is None or reduit is None or avant.shape != reduit.shape:
        return "shape"
    if float(np.abs(avant-reduit).mean()) >= GARDE_SCENE27:
        return "scene"
    if conseil.get("cmd") in sans_effet:
        return "no-op"
    if journal is not None and journal.progresse(t, fenetre_gain):
        return "scoring"
    return ""


class Audit27:
    """At a quarter, a half and three quarters of the game's time, a game whose score has stopped rising is
    audited: the coach gets the journal's digest and the frames before the losses, and must change tactics."""

    def __init__(self, parts=AUDIT_PARTS27, calme=AUDIT_CALME27):
        self.parts, self.calme = tuple(parts), calme
        self.faits = 0                                       # audits asked so far

    def du(self, t, reste, journal):
        """True once per mark, when the mark is passed and the journal says the game is stalled."""
        if reste is None or self.faits >= len(self.parts):
            return False
        total = t+float(reste)
        if total <= 0. or t < self.parts[self.faits]*total:
            return False
        self.faits += 1
        return journal.stagne(t, min(self.calme, .2*total))
