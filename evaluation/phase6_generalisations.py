"""Comparaison appariée sans cible annulaire et confirmation par familles réservées."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from agent.candidat_phase5 import AgentPhase5
from agent.candidat_phase6 import AgentPhase6
from agent.commandes import FLECHES
from agent.protocole import Observation
from evaluation.navigateur import quantiles_ms
from evaluation.phase5_causal import HasardCausal, MondeCausal, MECANIQUE_CHANGEANTE


DEVELOPPEMENT_TERRAIN = (
    ("direct", "carre", False), ("inertie", "losange", False), ("permutation", "triangle", True),
)
CONFIRMATION_TERRAIN = (
    ("effet_differe", "triangle", False), ("camera_et_inertie", "carre", False),
    ("discret", "rectangle", False), (MECANIQUE_CHANGEANTE, "losange", False),
    ("direct", "multiple", True), ("permutation", "mobile", True),
)
GRAINES_DEV_TERRAIN = (983, 991, 997)
GRAINES_CONFIRMATION_TERRAIN = (1009, 1013, 1019, 1021, 1031, 1033)
COULEURS_TERRAIN = {"cyan": (24, 231, 222), "yellow": (245, 224, 33), "magenta": (226, 57, 198),
                    "green": (33, 216, 77), "orange": (249, 127, 34)}


class MondeTerrain(MondeCausal):
    def __init__(self, mecanique, forme, avec_indice, graine):
        super().__init__(mecanique, graine)
        self.forme = forme
        self.indice = avec_indice
        self.nom_cible = self.rng.choice(tuple(COULEURS_TERRAIN))
        self.palette = [c for c in COULEURS_TERRAIN if c != self.nom_cible]
        self.point_cible = self.but.copy()
        self.decalage_image = np.zeros(2)

    def agir(self, commande):
        if self.forme == "mobile":
            self.but[1] = self.point_cible[1] + .075 * np.sin(self.pas * .052)
        return super().agir(commande)

    def observer(self, derniere):
        w, h = self.dimension
        image = Image.new("RGB", self.dimension, self.noir)
        dessin = ImageDraw.Draw(image)
        if self.texture:
            doux = tuple(x + 16 for x in self.noir)
            for x in range(0, w, 13):
                dessin.line((x, 0, x, h), fill=doux)
        deplacement = (np.array((.042 * np.sin(self.pas * .22), .025 * np.cos(self.pas * .17)))
                       if self.camera else np.zeros(2))
        self.decalage_image = deplacement

        def point(pos):
            return (np.asarray(pos) + deplacement) * np.array((w, h))

        def boite(pos, rw, rh):
            a, b = point(pos)
            return a - rw, b - rh, a + rw, b + rh

        for i, pos in enumerate(self.decors):
            dessin.rectangle(boite(pos, w * .011, w * .011), fill=COULEURS_TERRAIN[self.palette[i % len(self.palette)]])
        dessin.ellipse(boite(self.pos, w * .013, w * .014), fill=COULEURS_TERRAIN[self.palette[-1]])
        c = COULEURS_TERRAIN[self.nom_cible]
        x, y = point(self.but)
        r = w * .046
        if self.forme == "triangle":
            dessin.polygon(((x, y - r), (x - r, y + r), (x + r, y + r)), fill=c)
        elif self.forme == "losange":
            dessin.polygon(((x, y - r), (x - r, y), (x, y + r), (x + r, y)), fill=c)
        elif self.forme == "rectangle":
            dessin.rectangle(boite(self.but, r * 1.18, r * .58), fill=c)
        else:
            dessin.rectangle(boite(self.but, r * .83, r * .83), fill=c)
        if self.forme == "multiple":
            autre = (.62 if self.but[0] < .40 else .45, .77 if self.but[1] < .52 else .19)
            dessin.rectangle(boite(autre, r * 1.06, r * .79), fill=COULEURS_TERRAIN[self.palette[1]])
        f = io.BytesIO()
        image.save(f, format="JPEG", quality=84)
        description = f"Guide the piece to the {self.nom_cible} destination." if self.indice else "Finish the task."
        return Observation(f.getvalue(), self.pas * .2, last_action=derniere,
                           info={"width": w, "height": h, "description": description,
                                 "controls": "Use the arrow keys to steer. Wait to remain idle."})


def jouer_terrain(mecanique, forme, avec_indice, graine, agent, budget, neutre=False):
    monde = MondeTerrain(mecanique, forme, avec_indice, graine)
    if neutre:
        monde.indice = False
        monde.nom_cible = monde.palette[0]
    phase, historique, temps = Counter(), [], []
    observees, bonnes, refus = 0, 0, 0
    action_prec = {}
    debut_distance = monde.distance()
    accepte = False
    for _ in range(budget):
        obs = monde.observer(action_prec)
        debut = perf_counter()
        action = agent.step(obs, [])
        temps.append(1000 * (perf_counter() - debut))
        phase[action.meta.get("phase", action.tool)] += 1
        cle = action.params.get("key") if action.tool == "press_key" else None
        valide = cle in FLECHES if action.tool == "press_key" else action.tool in {"skip", "wait"}
        refus += not valide
        action_prec = {"ok": valide, "tool": action.tool}
        acgx = getattr(agent, "acgx", None)
        scene = getattr(acgx, "scene", None)
        if scene and scene.mode != "ambigu" and scene.cible in scene.entites:
            observees += 1
            e = scene.entites[scene.cible]
            bonnes += np.linalg.norm([e.x - monde.but[0] - monde.decalage_image[0],
                                      e.y - monde.but[1] - monde.decalage_image[1]]) < .065
        accepte = monde.agir(cle if valide else None)
        if monde.changeante and monde.pas == 45:
            historique.clear()
            debut_distance = max(monde.distance(), .001)
        historique.append(monde.distance())
        if accepte and not neutre:
            break
    acgx = getattr(agent, "acgx", None)
    return {"famille": mecanique, "forme": forme, "graine": graine, "reussite": bool(accepte), "decisions": len(temps),
            "score": 1. if accepte else float(np.clip(1. - min(historique) / debut_distance, 0., .999)),
            "premier_objectif": monde.premier_objectif if monde.changeante else None,
            "latences_ms": quantiles_ms(temps), "decouverte": acgx.decouverte if acgx else None,
            "ruptures": len(getattr(acgx.banque, "alertes", ())) if acgx else 0, "refus": refus,
            "cible_frames": observees, "cible_correcte_frames": int(bonnes), "phases": dict(phase)}


def intervalle_paire(scores):
    rng = np.random.default_rng(811701)
    s = np.asarray(scores)
    boots = rng.choice(s, size=(2000, len(s)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(boots, (.025, .975))]


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--budget", type=int, default=150)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--variantes", nargs="+")
    a = p.parse_args()
    graines = GRAINES_CONFIRMATION_TERRAIN if a.validation else GRAINES_DEV_TERRAIN
    familles = CONFIRMATION_TERRAIN if a.validation else DEVELOPPEMENT_TERRAIN
    variantes = {
        "hasard": HasardCausal, "phase5": lambda _: AgentPhase5(), "phase6": lambda _: AgentPhase6(),
        "sans_semantique": lambda _: AgentPhase6(semantique=False),
        "sans_rupture": lambda _: AgentPhase6(rupture=False),
        "sondes_actives": lambda _: AgentPhase6(actif=True),
        **{mode: (lambda _, m=mode: AgentPhase6(mode=m)) for mode in ("direct", "multi", "robuste", "cem")},
    }
    rapport = {}
    for nom in a.variantes or variantes:
        cours = [jouer_terrain(f, forme, indice, g, variantes[nom](g), a.budget)
                 for f, forme, indice in familles for g in graines]
        rapport[nom] = {"score_moyen": fmean(e["score"] for e in cours), "score_median": median(e["score"] for e in cours),
                        "reussites": sum(e["reussite"] for e in cours), "echecs_complets": sum(e["score"] <= .05 for e in cours),
                        "episodes": cours}
        print(nom, rapport[nom]["reussites"], len(cours), round(rapport[nom]["score_moyen"], 4), flush=True)
    base = rapport.get("phase5")
    if base:
        for r in rapport.values():
            r["ic95_delta_score_vs_phase5"] = intervalle_paire(
                [e["score"] - f["score"] for e, f in zip(r["episodes"], base["episodes"], strict=True)],
            )
    doc = {"graines": graines, "familles": familles, "budget": a.budget, "mode": "simulation_acceleree",
           "critere_developpement": "Gain sur nouvelles formes, zéro refus et absence de surcoût critique.",
           "resultats": rapport}
    a.sortie.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    principal()
