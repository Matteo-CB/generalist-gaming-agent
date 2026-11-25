"""Closed-loop RGB DAgger pilot, with an equal-budget imitation control."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from agent.commandes_phase7 import capacites_publiques
from agent.interception_visuelle import objets_visuels
from agent.protocole import Action
from agent.vision_locale import _miniature_rgb
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.revisions_phase8 import revision_phase8

TOUCHES = (None, "ArrowLeft", "ArrowRight", "Space")
DUREES = (50, 110, 170)
CLASSES = ((None, 0), *((cle, ms) for cle in TOUCHES[1:] for ms in DUREES))
OBJETS_MAX = 8
SIGNATURE = 2 * 12 * 8 + OBJETS_MAX * 4 + len(TOUCHES)


def exemple(action, touches):
    cle = action.params.get("key") if action.tool == "press_key" else None
    if cle not in touches:
        return 0
    duree = float(action.params.get("hold_ms", 160))
    return CLASSES.index((cle, min(DUREES, key=lambda ms: abs(ms - duree))))


def encoder(objets, pixels, precedent, touches):
    grille = np.zeros((OBJETS_MAX, 4), dtype=np.float32)
    objets = sorted(objets, key=lambda o: (-o.taille, o.y, o.x))[:OBJETS_MAX]
    for i, o in enumerate(objets):
        grille[i] = o.x, o.y, o.largeur, o.hauteur
    return np.concatenate((pixels, pixels - precedent if precedent is not None else np.zeros_like(pixels),
                           grille.ravel(), [float(t in touches) for t in TOUCHES])).astype(np.float32)


class ActeurRGB:
    def __init__(self, enseignant, collecte, rng, eleve, beta):
        self.enseignant, self.collecte, self.rng = enseignant, collecte, rng
        self.eleve, self.beta = eleve, beta
        self.precedent = None
        self.commandes = None
        self.controles = None

    def __call__(self, obs, outils):
        expert = self.enseignant(obs, outils) if self.enseignant is not None else None
        if self.eleve is None and self.collecte is None:
            return expert
        texte = str(obs.info.get("controls", ""))
        if self.controles != texte:
            self.controles = texte
            self.commandes = capacites_publiques(texte).touches
        with Image.open(io.BytesIO(obs.image)) as miniature:
            pixels = np.asarray(miniature.convert("L").resize((12, 8), Image.Resampling.BOX),
                                dtype=np.float32).ravel() / 255.
        image = _miniature_rgb(obs.image, 104)
        x = encoder(objets_visuels(image) if image is not None else (), pixels, self.precedent, self.commandes)
        self.precedent = pixels
        if self.collecte is not None:
            self.collecte.append((x, exemple(expert, self.commandes)))
        if self.eleve is None or self.beta and self.rng.random() < self.beta:
            return expert
        scores = self.eleve.score(x)
        legaux = [i for i, (cle, _) in enumerate(CLASSES) if cle is None or cle in self.commandes]
        cle, ms = CLASSES[max(legaux, key=lambda i: scores[i])]
        meta = {"phase": "dagger_rgb"}
        return (Action("press_key", {"key": cle, "hold_ms": ms}, meta)
                if cle is not None else Action("wait", {}, meta))


class EleveRGB:
    def __init__(self, echantillons):
        if not echantillons:
            raise ValueError("Aucune observation RGB étiquetée")
        rng = np.random.default_rng(17957)
        x, y = (np.array(v) for v in zip(*echantillons))
        self.moyenne = x.mean(axis=0)
        self.ecart = np.maximum(x.std(axis=0), .045)
        x = np.clip((x-self.moyenne)/self.ecart, -5, 5)
        self.w = rng.normal(0, .09, (SIGNATURE, 32)).astype(np.float32)
        self.b = np.zeros(32, np.float32)
        self.v = rng.normal(0, .07, (32, len(CLASSES))).astype(np.float32)
        self.c = np.zeros(len(CLASSES), np.float32)
        poids = 1 / np.sqrt(np.maximum(1, np.bincount(y, minlength=len(CLASSES))))
        poids /= poids[y].mean()
        for _ in range(55):
            ordre = rng.permutation(len(y))
            for i in range(0, len(y), 64):
                j = ordre[i:i+64]
                a, cibles = x[j], y[j]
                h = np.tanh(a @ self.w + self.b)
                z = h @ self.v + self.c
                p = np.exp(z-z.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
                p[np.arange(len(j)), cibles] -= 1
                p *= (.045 * poids[cibles] / len(j))[:, None]
                d = (p @ self.v.T) * (1-h*h)
                self.w -= a.T @ d
                self.b -= d.sum(axis=0)
                self.v -= h.T @ p
                self.c -= p.sum(axis=0)

    def score(self, x):
        return np.tanh(np.clip((x-self.moyenne)/self.ecart, -5, 5) @ self.w + self.b) @ self.v + self.c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", type=Path, required=True)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    cfg = json.loads(Path(__file__).with_name("protocole_pilotes_phase8.json").read_bytes())["dagger_rgb"]
    correctif = json.loads(Path(__file__).with_name("protocole_dagger_rgb_reprise.json").read_bytes())
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    leaderboard_local.RACINE = Path(os.environ.get("GGA_REPO_SOURCE", leaderboard_local.RACINE))
    champion, sha = revision_phase8("champion")
    os.chdir(source)
    sys.path.insert(0, str(source))
    rapport = {"config": cfg, "correctif_graine": correctif, "champion_code_sha256": sha, "jeux": {}, "parametres": SIGNATURE*32+32*len(CLASSES)+32+len(CLASSES)}
    collecte_initiale, collecte_expert, collecte_dagger = [], [], []

    def boucle(bloc, fabriquer):
        for j, (jeu, tache) in enumerate(cfg["jeux"]):
            fixe = jeu == correctif["jeu"]
            graines = [correctif["graine_native"]] * len(cfg[bloc]) if fixe else cfg[bloc]
            objectif = correctif["taches"][bloc] if fixe else tache
            for i, graine in enumerate(graines):
                variantes = fabriquer()
                noms = list(variantes)
                rotation = (i+j) % len(noms)
                ordre = noms[rotation:] + noms[:rotation]
                rapport["jeux"].setdefault(bloc, []).append(asyncio.run(mesurer(
                    source, jeu, [graine], cfg["budget"], [objectif], ordre, a.port, True, True, variantes)))
                rapport["jeux"][bloc][-1]["repetition"] = i
                rapport["etiquettes"] = {nom: dict(Counter(y for x, y in traj)) for nom, traj in (
                    ("initiale", collecte_initiale), ("expert", collecte_expert), ("dagger", collecte_dagger))}
                sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n", encoding="utf8")

    def acteur(collecte, eleve=None, beta=0.):
        def par_graine(graine):
            expert = champion().step if collecte is not None or eleve is None else None
            return ActeurRGB(expert, collecte, np.random.default_rng(graine+17959), eleve, beta)
        return par_graine

    boucle("imitation", lambda: {"expert": acteur(collecte_initiale)})
    initial = EleveRGB(collecte_initiale)
    boucle("recollecte", lambda: {
        "expert": acteur(collecte_expert), "dagger": acteur(collecte_dagger, initial, cfg["beta"]),
    })
    n = min(len(collecte_expert), len(collecte_dagger))
    if not n:
        raise RuntimeError("Recollecte vide")
    rng = np.random.default_rng(17971)
    replis = [rng.choice(len(donnees), n, replace=False) for donnees in (collecte_expert, collecte_dagger)]
    imitation, dagger = (EleveRGB(collecte_initiale + [donnees[i] for i in indices])
                         for donnees, indices in zip((collecte_expert, collecte_dagger), replis))
    rapport["etiquettes_par_methode"] = len(collecte_initiale) + n
    boucle("evaluation", lambda: {
        "expert": acteur(None), "imitation": acteur(None, imitation), "dagger": acteur(None, dagger),
    })


if __name__ == "__main__":
    main()
