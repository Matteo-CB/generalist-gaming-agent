"""Transfert XLand aux observations RGB égocentriques du rendu public."""

from __future__ import annotations

import argparse
import io
import json
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np
from PIL import Image

from agent.affordances_spatiales import AgentAffordances
from agent.competences_spatiales import AgentSpatial
from agent.competences_visuelles import Vue
from entrainement.shinka_phase2 import AMORCE
from evaluation.competences_xland import TUILES
from evaluation.navigateur import quantiles_ms
from evaluation.phase4_xland import FAMILLES


GRAINES = (9137, 9151, 9157, 9161, 9173, 9181)


class DecodeurGrilleRGB:
    """Prototypes visuels obtenus du moteur de rendu avant les épisodes."""

    def __init__(self, *, avec_bords=True, augmenter=False):
        from xminigrid.core.constants import NUM_COLORS
        from xminigrid.rendering.rgb_render import render_tile

        self.indice = 0 if avec_bords else 1
        self.labels = [(nom, couleur) for nom in TUILES for couleur in range(NUM_COLORS)]
        exemples = np.stack([
            np.stack([render_tile((i, couleur)) for couleur in range(NUM_COLORS)])
            for i in range(len(TUILES))
        ]).reshape(-1, 32, 32, 3)
        groupes = [exemples]
        if augmenter:
            for couleur, taille in (((.85, .92, 1.), 28), ((1., .85, .96), 28),
                                    ((1.06, .96, .86), 28), ((.95, 1.06, 1.03), 35)):
                groupes.append(np.stack([degrader(e, (np.asarray(couleur), taille, 83)) for e in exemples]))
        self.labels *= len(groupes)
        self.prototypes = self.decrire(np.concatenate(groupes))
        self.normes = np.sum(self.prototypes**2, axis=1)

    def decrire(self, patches):
        return patches[:, self.indice::4, self.indice::4, :].reshape(len(patches), -1).astype(np.float32) / 255

    def lire(self, image, but):
        t = image.shape[0] // 32
        patches = image.reshape(t, 32, t, 32, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 32, 32, 3)
        signaux = self.decrire(patches)
        couts = self.normes - 2 * signaux @ self.prototypes.T
        indices = np.argmin(couts, axis=1).reshape(t, t)
        return Vue(tuple(tuple(self.labels[i] for i in ligne) for ligne in indices), but)


@lru_cache(maxsize=24)
def creer(nom, budget, rgb):
    import jax
    import xminigrid

    env, params = xminigrid.make(nom, max_steps=budget)
    if rgb:
        from xminigrid.experimental.img_obs import RGBImgObservationWrapper

        env = RGBImgObservationWrapper(env)
    return params, jax.jit(env.reset), jax.jit(env.step)


def degrader(image, bruit):
    # Les paramètres d'apparence sont fixés pour chaque épisode et inconnus du décodeur.
    couleurs, taille, qualite = bruit
    image = Image.fromarray(np.clip(image * couleurs, 0, 255).astype(np.uint8))
    dimension = image.width
    image = image.resize((taille, taille), Image.Resampling.BILINEAR)
    flux = io.BytesIO()
    image.save(flux, format="JPEG", quality=qualite)
    flux.seek(0)
    with Image.open(flux) as jpeg:
        return np.asarray(jpeg.resize((dimension, dimension), Image.Resampling.BILINEAR).convert("RGB"))


def episode(nom, but, graine, budget, variante, decodeur, *, fabrique=None):
    import jax

    rgb = variante != "natif"
    params, reset, step = creer(nom, budget, rgb)
    t = reset(params, jax.random.key(graine))
    if fabrique is None:
        fabrique = AgentSpatial if variante == "memoire_rgb" else AgentAffordances
    agent = fabrique(AMORCE)
    rng = Random(graine)
    bruit = (np.array([rng.uniform(.85, 1.08) for _ in range(3)]), rng.choice((196, 224, 280)), rng.randint(75, 91))
    latences, score = [], 0.
    for i in range(budget):
        observation = np.asarray(t.observation)
        debut = perf_counter()
        if rgb:
            if variante.startswith("dependances_rgb_degrade"):
                observation = degrader(observation, bruit)
            vue = decodeur.lire(observation, but)
        else:
            vue = Vue(tuple(tuple((TUILES[int(k)], int(v)) for k, v in ligne) for ligne in observation), but)
        action = agent.step(vue)
        latences.append((perf_counter() - debut) * 1000)
        t = step(params, t, action)
        score += float(t.reward)
        if bool(t.last()):
            break
    return {"famille": nom, "graine": graine, "score": score, "reussite": score > 0, "decisions": i + 1,
            "latences_ms": quantiles_ms(latences), "diagnostic": dict(agent.diagnostics)}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graines", nargs="+", type=int, default=GRAINES)
    p.add_argument("--budget", type=int, default=320)
    p.add_argument("--robustesse", action="store_true", help="Compare des prototypes augmentés et de base sous dégradation.")
    p.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    decodeur = DecodeurGrilleRGB()
    if a.robustesse:
        configurations = {"dependances_rgb_degrade": decodeur,
                          "dependances_rgb_degrade_augmentee": DecodeurGrilleRGB(augmenter=True)}
    else:
        configurations = {"natif": decodeur, "memoire_rgb": decodeur,
                          "dependances_rgb_sans_bords": DecodeurGrilleRGB(avec_bords=False),
                          "dependances_rgb": decodeur, "dependances_rgb_degrade": decodeur}
    rep = {}
    for variante, percoit in configurations.items():
        episodes = [episode(n, b, g, a.budget, variante, percoit) for n, b in FAMILLES for g in a.graines]
        rep[variante] = {"moyenne": fmean(e["score"] for e in episodes),
                         "reussites": sum(e["reussite"] for e in episodes), "episodes": episodes}
        print(variante, rep[variante]["reussites"], len(episodes), round(rep[variante]["moyenne"], 4), flush=True)
    a.sortie.write_text(json.dumps({"budget": a.budget, "interface_rgb": "RGBImgObservationWrapper",
                                   "graines": a.graines, "resultats": rep}, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    principal()
