"""Compare l'acteur visuel réactif au candidat courant sur des arènes appariées."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
from pathlib import Path

from agent.candidat import AgentCandidat
from evaluation.arenes import Balises, DEPLACEMENTS, Relais, executer_arenes
from harnais_local.chargeur import RACINE


class RelaisObstacles(Relais):
    def __init__(self, graine: int) -> None:
        super().__init__(graine)
        self.murs = self.creer_murs(graine)

    def creer_murs(self, graine: int) -> set[tuple[int, int]]:
        cases = [(x, y) for x in range(1, 9) for y in range(1, 5)
                 if (x, y) != self.origine and (x, y) not in self.colis]
        return set(random.Random(graine ^ 2027).sample(cases, 9))

    def touche(self, nom: str) -> None:
        if nom in DEPLACEMENTS:
            x, y = self.position
            dx, dy = DEPLACEMENTS[nom]
            if (x + dx, y + dy) in self.murs:
                return
        super().touche(nom)

    def dessiner(self, dessin) -> None:
        super().dessiner(dessin)
        if self.actif:
            for x, y in self.murs:
                a, b = 30 + 42 * x, 36 + 42 * y
                dessin.rectangle((a, b, a + 39, b + 39), fill="#788183")


class PlateauContinu(RelaisObstacles):
    description = "Collect the marked tiles on an open board."
    controles = "Press Space to start. Tap an arrow key for one grid step."
    dimensions = (8, 7)
    origine = (3, 4)

    def creer_murs(self, graine: int) -> set[tuple[int, int]]:
        colonnes = (2, 5) if graine % 3 else (1, 6)
        gauche, droite = colonnes
        murs = {(gauche, y) for y in (3, 4, 5)} | {(droite, y) for y in (1, 2, 3)}
        return murs - self.colis

    def avancer(self, frame, boutons, pointeur) -> None:
        self.heure = frame

    def dessiner(self, dessin) -> None:
        if not self.actif:
            super().dessiner(dessin)
            return
        for x in range(self.dimensions[0]):
            for y in range(self.dimensions[1]):
                a, b = 56 + 44 * x, 23 + 36 * y
                fond = "#3b453a" if (x + y) % 2 else "#334035"
                dessin.rounded_rectangle((a, b, a + 40, b + 32), radius=5, fill=fond)
                if (x, y) in self.murs:
                    dessin.rectangle((a + 3, b + 4, a + 37, b + 28), fill="#768296")
                if (x, y) in self.colis:
                    dessin.ellipse((a + 13, b + 9, a + 27, b + 23), fill="#f2b1b6")
        x, y = self.position
        a, b = 56 + 44 * x, 23 + 36 * y
        dessin.polygon(((a + 20, b + 3), (a + 37, b + 16), (a + 20, b + 29), (a + 3, b + 16)), fill="#dbe3fb")
        dessin.rectangle((350, 304, 350 + self.heure % 100, 305), fill="#dfb541")


class BalisesMobiles(Balises):
    description = "Charge moving beacons. Ignore the decorative marks."
    controles = "Click PLAY to start. Hold the left mouse button over a moving beacon."

    def __init__(self, graine: int) -> None:
        super().__init__(graine)
        alea = random.Random(graine ^ 407)
        self.couleur = alea.choice(("#bd376c", "#46cfad", "#fd9b48", "#7168e8"))
        self.rayon = alea.choice((25, 30, 35))
        self.heure = 0

    def centre(self):
        x, y = self.balises[self.index]
        phase = self.heure / 10
        return x + round(33 * math.sin(phase)), y + round(19 * math.cos(phase))

    def avancer(self, frame, boutons, pointeur) -> None:
        self.heure = frame
        if not self.actif:
            super().avancer(frame, boutons, pointeur)
            return
        if self.points == self.maximum:
            return
        x, y = self.centre()
        touche = (
            pointeur is not None and "left" in boutons
            and (x - pointeur[0]) ** 2 + (y - pointeur[1]) ** 2 <= self.rayon ** 2
        )
        self.charge = self.charge + 1 if touche else 0
        if self.charge >= 5:
            self.points += 1
            self.index = (self.index + 1) % self.maximum
            self.charge = 0

    def dessiner(self, dessin) -> None:
        if not self.actif:
            super().dessiner(dessin)
            return
        dessin.rectangle((28, 54, 40, 180), fill="#7c9a88")
        dessin.polygon(((400, 82), (419, 111), (388, 105)), fill="#cbb34d")
        dessin.rectangle((320, 267, 394, 274), fill="#80acd5")
        a, b = self.centre()
        rayon = self.rayon
        dessin.ellipse((a - rayon, b - rayon, a + rayon, b + rayon), fill=self.couleur)
        dessin.ellipse((a - 7, b - 7, a + 7, b + 7), fill="#dedee8")


async def comparer(graines: list[int], tours: int, *, navigation_visuelle: bool = False):
    arenes = (Relais, Balises, RelaisObstacles, BalisesMobiles)
    if navigation_visuelle:
        arenes += (PlateauContinu,)
    base = await executer_arenes(
        graines, tours, lambda: AgentCandidat(vision_reactive=navigation_visuelle), arenes=arenes,
    )
    vision = await executer_arenes(
        graines, tours, lambda: AgentCandidat(
            vision_reactive=True, navigation_visuelle=navigation_visuelle,
        ), arenes=arenes,
    )
    comparaisons = {}
    for arene in arenes:
        nom = arene.__name__.lower()
        avant = [e["score_normalise"] for k, e in base["episodes"].items() if k.split(":")[0] == nom]
        apres = [e["score_normalise"] for k, e in vision["episodes"].items() if k.split(":")[0] == nom]
        ecarts = [b - a for a, b in zip(avant, apres, strict=True)]
        comparaisons[nom] = {"avant": statistics.fmean(avant), "apres": statistics.fmean(apres),
                             "hausse": sum(e > 0 for e in ecarts), "baisse": sum(e < 0 for e in ecarts)}
    variante = "navigation_visuelle" if navigation_visuelle else "vision_reactive"
    return {"mode": "arenes_appariees_synthetiques", "graines": graines, "tours": tours,
            "comparaisons": comparaisons, "reference": base, variante: vision}


def principal():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graines", nargs="+", type=int, default=[101, 103, 107, 109])
    parser.add_argument("--tours", type=int, default=70)
    parser.add_argument("--sortie", type=Path, default=RACINE / "build" / "comparaison-vision.json")
    parser.add_argument("--navigation-visuelle", action="store_true", help="Compare avec et sans navigation visuelle")
    args = parser.parse_args()
    if args.tours <= 0 or len(args.graines) != len(set(args.graines)):
        parser.error("Choisir une durée positive et des graines distinctes.")
    resultat = asyncio.run(comparer(args.graines, args.tours, navigation_visuelle=args.navigation_visuelle))
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    for nom, mesure in resultat["comparaisons"].items():
        print(f"{nom} : {mesure['avant']:.3f} -> {mesure['apres']:.3f}")
    variante = "navigation_visuelle" if args.navigation_visuelle else "vision_reactive"
    if any(resultat[nom]["actions_refusees"] for nom in ("reference", variante)):
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
