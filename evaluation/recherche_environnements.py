"""Dynamique et mesure de tâches originales, indépendantes des jeux Kaggle."""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from statistics import fmean
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from agent.protocole import Observation, ToolSpec
from agent.reflexes_recherche import COULEURS


@dataclass(frozen=True)
class Famille:
    nom: str
    inertie: float
    rotation: float = 0
    vent: float = 0
    vitesse_cible: float = 0
    change: bool = False
    atterrissage: bool = False


ENTRAINEMENT = (Famille("direction", .15), Famille("glisse", .8))
DEVELOPPEMENT = (
    Famille("axes_croises", .42, rotation=.62),
    Famille("interception", .52, vitesse_cible=.021),
)
VALIDATION = (
    Famille("derive_externe", .63, vent=.012),
    Famille("atterrissage", .79, vent=.008, atterrissage=True),
    Famille("changement_controles", .45, rotation=.35, change=True),
)
TOURS_COMPLETS = 100
MAXIMUM = 5
TOUCHES = {
    "ArrowRight": (1, 0), "ArrowLeft": (-1, 0), "ArrowDown": (0, 1), "ArrowUp": (0, -1),
    "d": (1, 0), "a": (-1, 0), "s": (0, 1), "w": (0, -1),
}
OUTILS = [ToolSpec(name=nom, description=nom, parameters={}) for nom in ("hold_keys", "press_key", "skip")]


class Monde:
    def __init__(self, famille: Famille, graine: int, tours: int) -> None:
        self.famille, self.tours = famille, tours
        rng = np.random.default_rng(graine)
        self.largeur, self.hauteur = ((160, 120), (192, 120), (144, 144))[graine % 3]
        self.couleurs = rng.choice(tuple(COULEURS), size=2, replace=False).tolist()
        self.wasd = graine % 3 == 0
        self.position = rng.uniform(.16, .84, 2)
        self.ancrages = rng.uniform(.16, .84, (MAXIMUM + 1, 2))
        self.vitesse = np.zeros(2)
        self.accent = rng.uniform(0, 6.28)
        self.force = rng.uniform(.021, .041)
        self.inertie = float(np.clip(famille.inertie + rng.uniform(-.06, .06), 0, .92))
        self.fond = tuple(map(int, rng.integers(11, 49, 3)))
        self.taille = int(rng.integers(6, 9))
        self.points = 0
        self.temps = 0

    def cible(self):
        angle = (self.temps + self.accent) / 8
        deplacement = np.array([math.sin(angle), math.cos(angle)]) * self.famille.vitesse_cible * 7
        return np.clip(self.ancrages[self.points] + deplacement, .12, .88)

    def jouer(self, entree) -> None:
        angle = self.famille.rotation
        if self.famille.change and self.temps >= self.tours // 4:
            angle += math.pi * .83
        c, s = math.cos(angle), math.sin(angle)
        direction = np.array([c * entree[0] - s * entree[1], s * entree[0] + c * entree[1]])
        vent = self.famille.vent * np.array([math.sin(self.temps / 15 + self.accent), .65])
        self.vitesse = np.clip(self.inertie * self.vitesse + self.force * direction + vent, -.095, .095)
        deplacement = self.position + self.vitesse
        self.position = np.clip(deplacement, .055, .945)
        self.vitesse *= self.position == deplacement
        self.temps += 1
        proche = np.linalg.norm(self.cible() - self.position) < .073
        atterri = not self.famille.atterrissage or np.linalg.norm(self.vitesse) < .034
        if proche and atterri and self.points < MAXIMUM:
            self.points += 1

    def observer(self, resultat):
        image = Image.new("RGB", (self.largeur, self.hauteur), self.fond)
        dessin = ImageDraw.Draw(image)
        for step in range(15, self.largeur, 26):
            dessin.line((step, 0, step, self.hauteur), fill=tuple(c + 8 for c in self.fond))
        for centre, couleur, anneau in ((self.cible(), self.couleurs[1], True), (self.position, self.couleurs[0], False)):
            x, y = centre * [self.largeur, self.hauteur]
            r = self.taille
            boite = (x - r, y - r, x + r, y + r)
            if anneau:
                dessin.ellipse(boite, outline=COULEURS[couleur], width=3)
            else:
                dessin.ellipse(boite, fill=COULEURS[couleur])
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG", quality=81)
        commandes = "Use WASD to move." if self.wasd else "Use the arrow keys to move."
        objectif = f"You are the {self.couleurs[0]} disc. Reach the {self.couleurs[1]} ring."
        info = {"width": self.largeur, "height": self.hauteur, "description": objectif, "controls": commandes}
        return Observation(image=tampon.getvalue(), elapsed_s=self.temps / 5, info=info, last_action=resultat)


def entree_action(action, wasd: bool) -> tuple[np.ndarray, bool]:
    if action.tool == "skip":
        return np.zeros(2), not action.params
    if action.tool == "press_key" and set(action.params) == {"key", "hold_ms"}:
        touches, duree = [action.params["key"]], action.params["hold_ms"]
    elif action.tool == "hold_keys" and set(action.params) == {"keys", "duration_ms"}:
        touches, duree = action.params["keys"], action.params["duration_ms"]
    else:
        return np.zeros(2), False
    if (
        type(touches) is not list or not 1 <= len(touches) <= 2 or type(duree) is not int or not 1 <= duree <= 200
        or any(type(k) is not str or k not in TOUCHES for k in touches) or len(set(touches)) != len(touches)
    ):
        return np.zeros(2), False
    pertinentes = tuple(TOUCHES)[4:] if wasd else tuple(TOUCHES)[:4]
    commandes = [TOUCHES[k] for k in touches if k in pertinentes]
    return np.asarray(commandes, dtype=float).sum(axis=0) if commandes else np.zeros(2), True


def mesurer(fabrique: Callable, familles: tuple[Famille, ...], graines: tuple[int, ...], tours: int) -> dict:
    episodes, decision_ms, age_ms = [], [], []
    for famille in familles:
        for graine in graines:
            monde = Monde(famille, graine, tours)
            agent = fabrique()
            rapports, refus, couverture, progression = {}, 0, 0, 0
            for _ in range(tours):
                capture = time.perf_counter_ns()
                obs = monde.observer(rapports)
                t0 = time.perf_counter_ns()
                action = agent.step(obs, OUTILS)
                t1 = time.perf_counter_ns()
                decision_ms.append((t1 - t0) / 1e6)
                age_ms.append((t1 - capture) / 1e6)
                entree, valide = entree_action(action, monde.wasd)
                refus += not valide
                couverture += bool(entree.any())
                rapports = {"ok": bool(valide), "tool": action.tool}
                monde.jouer(entree)
                progression += monde.points
            episodes.append({
                "famille": famille.nom, "graine": graine, "score": monde.points / MAXIMUM,
                "refus": refus, "couverture": couverture / tours, "progression": progression / (MAXIMUM * tours),
            })
    return {
        "episodes": episodes, "moyenne": fmean(e["score"] for e in episodes),
        "echecs": sum(e["score"] == 0 for e in episodes), "refus": sum(e["refus"] for e in episodes),
        "couverture": fmean(e["couverture"] for e in episodes),
        "progression_moyenne": fmean(e["progression"] for e in episodes),
        "decisions": len(decision_ms),
        "latence_ms": dict(zip(("p50", "p95", "p99"), map(float, np.percentile(decision_ms, [50, 95, 99])))),
        "age_capture_a_action_ms": dict(zip(("p50", "p95", "p99"), map(float, np.percentile(age_ms, [50, 95, 99])))),
    }
