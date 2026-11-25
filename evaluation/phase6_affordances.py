"""Évaluer des effets conditionnels depuis des indicateurs RGB sans types d'objets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw

from agent.memoire_evenements import MemoireEvenements


CAS_AFFORDANCES = ("chaine", "ressource_consommee", "stockage", "alternative")
GRAINES_AFFORDANCES = (13007, 13009, 13033, 13037, 13043, 13049, 13063, 13093)


class TableauVisible:
    def __init__(self, famille, graine):
        self.famille = famille
        rng = Random(graine)
        self.bits = list(range(6))
        self.actions = list(range(8))
        rng.shuffle(self.bits)
        rng.shuffle(self.actions)
        self.etat = 0
        self.cible = self.at(5)
        self.lumiere = [tuple(rng.randint(155, 242) for _ in range(3)) for _ in self.bits]
        self.ombre = [tuple(rng.randint(10, 71) for _ in range(3)) for _ in self.bits]

    def at(self, i):
        return 1 << self.bits[i]

    def image(self):
        image = Image.new("RGB", (120, 40), (5, 7, 8))
        dessin = ImageDraw.Draw(image)
        for i in range(6):
            for y, bits in ((5, self.etat), (25, self.cible)):
                couleur = self.lumiere[i] if bits & (1 << i) else self.ombre[i]
                dessin.rectangle((20*i+5, y, 20*i+15, y+10), fill=couleur)
        return np.asarray(image)

    def agir(self, entree):
        a = self.actions[entree]
        e, b = self.etat, self.at
        if a == 0:
            e |= b(0)
        elif a == 1 and e & b(0):
            e |= b(1)
            if self.famille == "ressource_consommee":
                e &= ~b(0)
        elif a == 2 and e & b(1):
            e |= b(2)
        elif a == 3 and e & b(2) and (not e & b(0) or self.famille != "stockage"):
            e |= b(3)
        elif a == 4:
            e &= ~b(0)
        elif a == 5 and e & b(3):
            e |= b(5)
        elif a == 6 and self.famille == "alternative" and e & b(1):
            e |= b(3)
        elif a == 7:
            e &= ~(b(1) | b(2))
        self.etat = e


def lire_tableau(image):
    def bits(y):
        return sum(1 << i for i, x in enumerate(range(10, 120, 20)) if image[y:y+3, x:x+3].mean() >= 115)
    return bits(8), bits(28)


def episode(famille, graine, actif, budget):
    jeu = TableauVisible(famille, graine)
    agent = MemoireEvenements(range(8))
    rng = Random(graine)
    for i in range(budget):
        etat, cible = lire_tableau(jeu.image())
        choix = agent.choisir(etat, cible) if actif else rng.randrange(8)
        jeu.agir(choix)
        if jeu.etat & jeu.cible:
            return {"famille": famille, "graine": graine, "reussite": True, "decisions": i + 1}
    return {"famille": famille, "graine": graine, "reussite": False, "decisions": budget}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--budget", type=int, default=48)
    a = p.parse_args()
    resultat = {}
    for nom, actif in (("hasard", False), ("memoire", True)):
        episodes = [episode(f, g, actif, a.budget) for f in CAS_AFFORDANCES for g in GRAINES_AFFORDANCES]
        resultat[nom] = {"episodes": episodes, "reussites": sum(e["reussite"] for e in episodes),
                         "decisions_moyennes": fmean(e["decisions"] for e in episodes)}
    a.sortie.write_text(json.dumps({"budget": a.budget, "resultats": resultat}, indent=2) + "\n", encoding="utf8")
    print({k: (r["reussites"], round(r["decisions_moyennes"], 2)) for k, r in resultat.items()})


if __name__ == "__main__":
    principal()
