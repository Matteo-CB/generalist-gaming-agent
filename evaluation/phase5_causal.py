"""Banc RGB à mécaniques modifiées et référentiels appariés."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, deque
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from agent.candidat_phase3 import AgentPhase3
from agent.candidat_phase4 import AgentPhase4
from agent.candidat_phase5 import AgentPhase5
from agent.commandes import FLECHES, VECTEURS
from agent.protocole import Action, Observation
from evaluation.leaderboard_local import charger_acteur_077
from evaluation.navigateur import quantiles_ms


MECANIQUES = {
    "direct": (False, 0., 0, False, False),
    "permutation": (True, 0., 0, False, False),
    "inertie": (False, .66, 0, False, False),
    "effet_differe": (True, 0., 2, False, False),
    "discret": (True, 0., 0, False, True),
    "camera_et_inertie": (True, .60, 1, True, False),
}
MECANIQUE_CHANGEANTE = "inverse_en_cours"
DEVELOPPEMENT = (691, 701, 709)
# Les variantes sont choisies sur le développement, puis évaluées sur ces graines.
VALIDATION = (1301, 1303, 1307, 1319, 1321, 1327, 1361, 1367)
BUDGET = 150


class MondeCausal:
    def __init__(self, famille, graine):
        self.changeante = famille == MECANIQUE_CHANGEANTE
        permutation, self.masse, retard, self.camera, self.discret = (
            (False, .30, 0, False, False) if self.changeante else MECANIQUES[famille]
        )
        self.rng = Random(graine)
        self.pos = np.asarray([self.rng.uniform(.24, .43), self.rng.uniform(.22, .70)])
        self.but = np.asarray([self.rng.uniform(.65, .81), self.rng.uniform(.26, .73)])
        if self.discret:
            self.pos = np.round(self.pos / .041) * .041
            self.but = np.round(self.but / .041) * .041
        self.vitesse = np.zeros(2)
        self.transfo = np.eye(2)
        if permutation:
            rotation = self.rng.choice((1, 2, 3))
            self.transfo = np.linalg.matrix_power(np.array(((0, -1), (1, 0))), rotation)
        self.attente = deque([(0, 0)] * (retard + 1), maxlen=retard + 1)
        self.force = .041 if self.discret else self.rng.uniform(.035, .055) * (1 - self.masse)
        self.pas = 0
        self.maintien = 0
        self.premier_objectif = False
        self.decors = ((.17, .13), (.30, .82), (.65, .13), (.81, .85), (.49, .87), (.86, .21))
        self.dimension = self.rng.choice(((244, 192), (320, 220), (320, 256)))
        self.couleurs = [tuple(self.rng.randint(95, 248) for _ in range(3)) for _ in range(8)]
        self.noir = tuple(self.rng.randint(7, 33) for _ in range(3))
        self.texture = self.rng.choice((False, True))

    def observer(self, derniere):
        w, h = self.dimension
        image = Image.new("RGB", self.dimension, self.noir)
        dessin = ImageDraw.Draw(image)
        if self.texture:
            doux = tuple(x + 18 for x in self.noir)
            for x in range(0, w, 14):
                dessin.line((x, 0, x, h), fill=doux)
        camera = np.array((.042 * np.sin(self.pas * .22), .025 * np.cos(self.pas * .17))) if self.camera else 0

        def projeter(pos, rayon):
            a, b = (np.asarray(pos) + camera) * np.array((w, h))
            return a - rayon, b - rayon, a + rayon, b + rayon

        for point, clr in zip(self.decors, self.couleurs):
            dessin.rectangle(projeter(point, w * .011), fill=clr)
        dessin.rectangle(projeter(self.pos, w * .013), fill=self.couleurs[-2])
        dessin.ellipse(projeter(self.but, w * .036), outline=self.couleurs[-1], width=max(2, round(w * .006)))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=87)
        return Observation(
            buf.getvalue(), self.pas * .2, last_action=derniere,
            info={"width": w, "height": h, "description": "Move the object you control to the marked ring and settle.",
                  "controls": "Use the arrow keys to steer. Wait to remain idle."},
        )

    def distance(self):
        return float(np.linalg.norm(self.pos - self.but))

    def agir(self, commande):
        if self.changeante and self.pas == 44:
            self.transfo = -self.transfo
            self.but = np.asarray((.22, .74 if self.but[1] < .5 else .27))
            self.maintien = 0
        self.attente.append(VECTEURS.get(commande, (0, 0)))
        self.vitesse = self.masse * self.vitesse + self.force * (self.transfo @ self.attente[0])
        apres = self.pos + self.vitesse
        self.pos = np.clip(apres, .08, .92)
        self.vitesse = np.where(apres == self.pos, self.vitesse, 0)
        self.maintien = self.maintien + 1 if self.distance() < .049 and np.linalg.norm(self.vitesse) <= .028 else 0
        self.pas += 1
        stable = self.maintien >= 2
        if self.changeante and self.pas <= 44:
            self.premier_objectif |= stable
            return False
        return stable


def jouer(famille, graine, agent, budget):
    monde = MondeCausal(famille, graine)
    initiale = monde.distance()
    phases, mesures, historique = Counter(), [], []
    derniere = {}
    refuses = 0
    series = False
    for _ in range(budget):
        obs = monde.observer(derniere)
        debut = perf_counter()
        action = agent.step(obs, [])
        mesures.append(1000 * (perf_counter() - debut))
        phases[action.meta.get("phase", action.tool)] += 1
        commande = action.params.get("key") if action.tool == "press_key" else None
        valide = commande in FLECHES if action.tool == "press_key" else action.tool in ("wait", "skip")
        refuses += not valide
        derniere = {"ok": valide, "tool": action.tool}
        series = monde.agir(commande if valide else None)
        if monde.changeante and monde.pas == 45:
            historique.clear()
            initiale = max(monde.distance(), .001)
        historique.append(monde.distance())
        if series:
            break
    acgx = getattr(agent, "acgx", None)
    return {
        "famille": famille, "graine": graine, "succes": series, "decisions": monde.pas,
        "score": 1. if series else max(0., min(.99, 1. - min(historique) / initiale)),
        "distance_finale": monde.distance(), "distance_toutes_les_10": historique[9::10], "refus": refuses,
        "latences_ms": quantiles_ms(mesures), "phases": dict(phases),
        "decouverte": acgx.decouverte if acgx else None, "reparations": acgx.repairs if acgx else None,
        "modele_final": list(acgx.modele_actif[1:]) if acgx and acgx.modele_actif else None,
        "premier_objectif": monde.premier_objectif if monde.changeante else None,
    }


class HasardCausal:
    def __init__(self, graine):
        self.rng = Random(graine)

    def step(self, obs, outils):
        touche = self.rng.choice((*FLECHES, None))
        return Action("press_key", {"key": touche}) if touche else Action("wait")


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--bascule", action="store_true", help="Teste l'inversion des commandes pendant un épisode.")
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--budget", type=int, default=BUDGET)
    a = p.parse_args()
    reference, empreinte = charger_acteur_077()
    variantes = {
        "hasard": HasardCausal, "12de028": lambda _: reference(), "phase3": lambda _: AgentPhase3(),
        "phase4": lambda _: AgentPhase4(), "commandes_seules": lambda _: AgentPhase5(causal=False),
        "sans_retard": lambda _: AgentPhase5(retard=False), "sans_inertie": lambda _: AgentPhase5(inertie=False),
        "sans_camera": lambda _: AgentPhase5(compenser=False), "sans_prediction": lambda _: AgentPhase5(predictif=False),
        "acgx": lambda _: AgentPhase5(),
    }
    graines = VALIDATION if a.validation else DEVELOPPEMENT
    familles = (MECANIQUE_CHANGEANTE,) if a.bascule else tuple(MECANIQUES)
    if a.bascule:
        variantes = {nom: variantes[nom] for nom in ("hasard", "phase4", "acgx")}
    resultats = {}
    for nom, construire in variantes.items():
        res = [jouer(f, g, construire(g), a.budget) for f in familles for g in graines]
        resultats[nom] = {"moyenne": fmean(e["score"] for e in res), "succes": sum(e["succes"] for e in res),
                          "refus": sum(e["refus"] for e in res), "episodes": res}
        print(nom, resultats[nom]["succes"], len(res), round(resultats[nom]["moyenne"], 4), flush=True)
    a.sortie.write_text(json.dumps({
        "reference_sha256": empreinte, "familles": familles, "graines": graines,
        "cadence_simulee_s": .2, "budget": a.budget, "temps_reel": False, "resultats": resultats,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
