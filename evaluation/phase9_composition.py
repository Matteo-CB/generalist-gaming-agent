"""Apprentissage de règles conditionnelles à partir d'indicateurs visibles permutés."""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw

from agent.etat_partage_phase9 import composantes_contraste, ndimage
from agent.memoire_evenements import MemoireConditionnelle, MemoireEvenements
from agent.vision_locale import _miniature_rgb


class TableauCompose:
    def __init__(self, famille, graine):
        rng = Random(graine)
        self.famille = famille
        self.rng = rng
        self.colonnes = list(range(7))
        self.actions = list(range(9))
        rng.shuffle(self.colonnes)
        rng.shuffle(self.actions)
        self.cible = self.bit(5) | self.bit(6)
        self.etat = self.bit(0) if famille == "inhibition_et_branche" else 0
        self.dimensions = rng.choice(((242, 74), (270, 68), (312, 85)))
        self.decor = tuple(rng.randint(3, 20) for _ in range(3))
        self.palettes = [([rng.randint(72, 108) for _ in range(3)],
                          [rng.randint(163, 236) for _ in range(3)]) for _ in self.colonnes]
        self.qualite = rng.randrange(42, 87)
        self.rayons = [(rng.randint(4, 7), rng.randint(4, 7)) for _ in self.colonnes]
        w, h = self.dimensions
        self.x = [int(w * (i + 1) / 8) + rng.randint(-3, 3) for i in range(7)]
        self.y = [int(h * .28) + rng.randint(-3, 3), int(h * .72) + rng.randint(-3, 3)]

    def bit(self, i):
        return 1 << self.colonnes[i]

    def capture(self):
        image = Image.new("RGB", self.dimensions, self.decor)
        draw = ImageDraw.Draw(image)
        for j, (y, val) in enumerate(zip(self.y, (self.etat, self.cible))):
            for i, (x, (a, b)) in enumerate(zip(self.x, self.rayons)):
                couleur = tuple(self.palettes[i][bool(val & (1 << i))])
                if (i + j) % 2:
                    draw.ellipse((x-a, y-b, x+a, y+b), fill=couleur)
                else:
                    draw.rectangle((x-a, y-b, x+a, y+b), fill=couleur)
        f = io.BytesIO()
        image.save(f, format="JPEG", quality=self.qualite)
        return f.getvalue()

    def appliquer(self, commande):
        a, b, e = self.actions[commande], self.bit, self.etat
        if a == 0:
            e |= b(0)
        elif a == 1 and e & b(0):
            e |= b(1)
            if self.famille == "ordre_et_consommation":
                e &= ~b(0)
        elif a == 2 and e & b(1):
            e |= b(2)
        elif a == 3:
            e |= b(3)
        elif a == 4 and (e & (b(2) | b(3))) == (b(2) | b(3)):
            e |= b(5)
        elif a == 5 and e & b(5) and (not e & b(0) or self.famille != "inhibition_et_branche"):
            e |= b(6)
        elif a == 6:
            e &= ~b(0)
        elif a == 7 and self.famille == "branche_convergence" and e & b(3):
            e |= b(1)
        elif a == 8:
            e &= ~(b(2) | b(3))
        self.etat = e


def decoder(image):
    a = _miniature_rgb(image, 230)
    if a is None:
        return None
    h, w = a.shape[:2]
    objets = sorted(composantes_contraste(a), key=lambda o: o.y)
    if len(objets) != 14 or objets[7].y - objets[6].y < .18:
        return None
    def ligne(os):
        r = 0
        for i, o in enumerate(sorted(os, key=lambda k: k.x)):
            y, x = round(o.y * h), round(o.x * w)
            r |= int(a[max(0,y-1):y+2, max(0,x-1):x+2].mean() >= 134) << i
        return r
    return ligne(objets[:7]), ligne(objets[7:])


def episode(famille, graine, acteur, budget):
    monde = TableauCompose(famille, graine)
    rng = Random(173 + graine)
    a = {"rejeu_exact": lambda: MemoireEvenements(range(9)),
         "conditions_apprises": lambda: MemoireConditionnelle(range(9), 7)}.get(acteur)
    agent = a() if a else None
    erreurs = 0
    for i in range(1, budget + 1):
        vue = decoder(monde.capture())
        if vue is None:
            erreurs += 1
            continue
        action = agent.choisir(*vue) if agent else rng.randrange(9)
        monde.appliquer(action)
        if monde.etat & monde.cible == monde.cible:
            break
    return {"famille": famille, "graine": graine, "succes": monde.etat & monde.cible == monde.cible,
            "decisions": i, "echecs_vision": erreurs, "plans": agent.chemins if agent else 0,
            "revisions": getattr(agent, "revisions", 0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", required=True, type=Path)
    a = p.parse_args()
    if ndimage is None:
        p.error("SciPy est nécessaire au décodage RGB. Installer requirements-recherche.txt.")
    protocole = json.loads(Path(__file__).with_name("protocole_phase9_composition.json").read_text(encoding="utf-8-sig"))
    r = {}
    for nom in protocole["agents"]:
        e = [episode(f, g, nom, protocole["budget"]) for f in protocole["familles_reservees"] for g in protocole["graines"]]
        r[nom] = {"episodes": e, "succes": sum(x["succes"] for x in e), "echecs_vision": sum(x["echecs_vision"] for x in e),
                  "decisions": fmean(x["decisions"] for x in e),
                  "succes_par_famille": dict(Counter(x["famille"] for x in e if x["succes"]))}
    a.sortie.write_text(json.dumps({"protocole": protocole, "resultats": r}, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf8")
    print({k: [v["succes"], v["decisions"], v["echecs_vision"]] for k, v in r.items()})


if __name__ == "__main__":
    main()
