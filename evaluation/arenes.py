"""Arènes originales anonymes avec progression mesurable et entrées API 1.3."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from agent import Agent
from agent.candidat import AgentCandidat
from agent.protocole import verifier_cles_chaine
from harnais_local.chargeur import RACINE, resoudre_donnees

LARGEUR, HAUTEUR = 480, 320
DEPLACEMENTS = {"ArrowRight": (1, 0), "ArrowLeft": (-1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}


class Relais:
    description = "Collect as many lit parcels as possible by stepping on their tiles. Resume after each delivery window."
    controles = "Press Space to start or resume. Use arrow keys for one grid step per press."
    maximum = 12
    dimensions = (10, 6)
    origine = (5, 3)

    def __init__(self, graine: int) -> None:
        self.position = self.origine
        self.points = 0
        self.actif = False
        self.reprises = 0
        self.fermeture = 0
        self.heure = 0
        cellules = [(x, y) for x in range(self.dimensions[0]) for y in range(self.dimensions[1])]
        cellules.remove(self.origine)
        self.colis = set(random.Random(graine).sample(cellules, self.maximum))

    def touche(self, nom: str) -> None:
        if nom == "Space" and not self.actif:
            self.actif = True
            self.reprises += 1
            self.fermeture = self.heure + 48
        if not self.actif or nom not in DEPLACEMENTS:
            return
        dx, dy = DEPLACEMENTS[nom]
        x, y = self.position
        if 0 <= x + dx < self.dimensions[0] and 0 <= y + dy < self.dimensions[1]:
            self.position = x + dx, y + dy
        if self.position in self.colis:
            self.points += 1
            self.colis.remove(self.position)

    def avancer(self, frame, boutons, pointeur) -> None:
        self.heure = frame
        if self.actif and frame >= self.fermeture:
            self.actif = False

    def dessiner(self, dessin: ImageDraw.ImageDraw) -> None:
        if not self.actif:
            titre = "DELIVERY CLOSED - PRESS SPACE" if self.reprises else "DELIVERY - PRESS SPACE"
            dessin.rectangle((54, 115, 426, 205), fill="#2b2850")
            dessin.text((240, 160), titre, anchor="mm", font_size=17, fill="white")
            return
        for x in range(self.dimensions[0]):
            for y in range(self.dimensions[1]):
                a, b = 30 + 42 * x, 36 + 42 * y
                dessin.rectangle((a, b, a + 39, b + 39), fill="#344a63")
                if (x, y) in self.colis:
                    dessin.rectangle((a + 10, b + 10, a + 29, b + 29), fill="#ffc945")
        x, y = self.position
        a, b = 30 + 42 * x, 36 + 42 * y
        dessin.ellipse((a + 7, b + 7, a + 32, b + 32), fill="#4dffff")


class Balises:
    description = "Charge as many beacons as possible by holding the pointer over them. The next beacon then appears."
    controles = "Click PLAY to start. Move the pointer and hold the left mouse button over a beacon."
    maximum = 12

    def __init__(self, graine: int) -> None:
        alea = random.Random(graine)
        self.balises = [(alea.randint(100, 380), alea.randint(70, 250)) for _ in range(self.maximum)]
        self.points = self.charge = self.reprises = 0
        self.actif = False
        self.index = 0

    def touche(self, nom: str) -> None:
        pass

    def avancer(self, frame, boutons, pointeur) -> None:
        if pointeur is None or "left" not in boutons:
            self.charge = 0
            return
        x, y = pointeur
        if not self.actif:
            if abs(x - 240) <= 72 and abs(y - 160) <= 30:
                self.actif = True
                self.reprises += 1
            return
        if self.points == self.maximum:
            return
        a, b = self.balises[self.index]
        self.charge = self.charge + 1 if (x - a) ** 2 + (y - b) ** 2 <= 42 ** 2 else 0
        if self.charge >= 5:
            self.points += 1
            self.index = (self.index + 1) % self.maximum
            self.charge = 0

    def dessiner(self, dessin: ImageDraw.ImageDraw) -> None:
        if not self.actif:
            dessin.rounded_rectangle((168, 130, 312, 190), radius=12, fill="#2b6c5c")
            dessin.text((240, 160), "PLAY", anchor="mm", font_size=20, fill="white")
            return
        a, b = self.balises[self.index]
        dessin.ellipse((a - 42, b - 42, a + 42, b + 42), fill="#8555d2")
        dessin.ellipse((a - 18, b - 18, a + 18, b + 18), fill="#e4c8ff")
        dessin.rectangle((a - 20, b + 48, a - 20 + self.charge * 10, b + 52), fill="#ffc945")


class HoteArene:
    viewport = (LARGEUR, HAUTEUR)

    def __init__(self, scene, frames, fps, entrees, normaliser_touche) -> None:
        self.scene = scene
        self.frame = 0
        self.frame_limit = frames
        self.fps = fps
        self.page = self.keyboard = self.mouse = self
        self.entrees = entrees(self)
        self.normaliser_touche = normaliser_touche

    @property
    def episode_frame(self):
        return self.frame

    def elapsed(self):
        return self.frame / self.fps

    async def down(self, key=None, *, button=None):
        if key is not None:
            self.scene.touche(self.normaliser_touche(key))

    async def up(self, key=None, *, button=None):
        pass

    async def move(self, x, y):
        pass

    async def wheel(self, dx, dy):
        pass

    async def evaluate(self, script, arg=None):
        return True

    async def run_frames(self, n):
        for _ in range(n):
            self.frame += 1
            self.scene.avancer(self.frame, self.entrees.buttons, self.entrees.pointer)

    def image(self) -> bytes:
        image = Image.new("RGB", self.viewport, "#142130")
        dessin = ImageDraw.Draw(image)
        self.scene.dessiner(dessin)
        dessin.text((18, 296), f"Points {self.scene.points}", font_size=15, fill="white")
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG")
        return tampon.getvalue()


async def executer_arenes(graines, tours, construire_agent, *, arenes=(Relais, Balises)) -> dict:
    resoudre_donnees()
    from gga.inputs import Inputs
    from gga.lockstep import CADENCE, FPS
    from gga.protocol import MAX_KEYS, MAX_STEPS, Observation, normalize_key, tools, validate
    from gga.scoring import aggregate, normalize

    agent = construire_agent()
    limites = {"width": LARGEUR, "height": HAUTEUR, "fps": FPS, "grid_frames": CADENCE,
               "watchdog_frames": FPS * 10, "max_keys": MAX_KEYS, "max_steps": MAX_STEPS}
    outils = tools(LARGEUR, HAUTEUR)
    episodes = {}
    latences = []
    refus = 0
    for arene in arenes:
        for graine in graines:
            scene = arene(graine)
            hote = HoteArene(scene, tours * CADENCE, FPS, Inputs, normalize_key)
            base = {**limites, "description": scene.description, "controls": scene.controles}
            derniere = {}
            phases = Counter()
            erreurs = Counter()
            for _ in range(tours):
                info = {**base, "remaining_s": (hote.frame_limit - hote.frame) / FPS}
                obs = Observation(hote.image(), hote.elapsed(), info, held=hote.entrees.held(),
                                  program_left_s=hote.entrees.program_left(), last_action=derniere,
                                  frame=hote.frame, program=hote.entrees.program())
                t0 = time.perf_counter()
                action = agent.step(obs, outils)
                latences.append((time.perf_counter() - t0) * 1000)

                nom, params, phase = "skip", {}, "repli_harnais"
                valide = True
                try:
                    if not isinstance(action.tool, str) or not isinstance(action.params, dict) or not isinstance(action.meta, dict):
                        raise TypeError("Action doit contenir un nom str et deux dictionnaires JSON")
                    verifier_cles_chaine(action.meta, "meta")
                    verifier_cles_chaine(action.params, "params")
                    json.dumps({"params": action.params, "meta": action.meta}, allow_nan=False)
                    params = validate(action.tool, action.params, LARGEUR, HAUTEUR)
                    nom = action.tool
                    phase = action.meta.get("phase", nom)
                    if not isinstance(phase, str):
                        phase = nom
                except (AttributeError, TypeError, ValueError) as exc:
                    erreurs[str(exc)] += 1
                    valide = False
                verdict = await hote.entrees.start_at_point(nom, params)
                if verdict.get("ok", True):
                    phases[phase] += 1
                else:
                    erreurs[verdict["error"]] += 1
                derniere = {"tool": nom, **verdict, "ok": valide and verdict.get("ok", True)}
                await hote.entrees.advance(CADENCE, hold_last=True)
            refus += sum(erreurs.values())
            episodes[f"{arene.__name__.lower()}:{graine}"] = {
                "points": scene.points, "maximum": scene.maximum, "reprises": scene.reprises,
                "score_normalise": normalize(scene.points, scene.maximum),
                "erreurs": dict(erreurs), "phases": dict(phases),
            }
    return {"episodes": episodes, "moyenne_normalisee": aggregate({
        nom: mesure["score_normalise"] for nom, mesure in episodes.items()
    }), "actions_refusees": refus, "tours": len(latences),
        "latence_mediane_ms": statistics.median(latences), "latence_max_ms": max(latences)}


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graines", nargs="+", type=int, default=[13, 29, 47, 71])
    parser.add_argument("--tours", type=int, default=100)
    parser.add_argument("--sortie", type=Path, default=RACINE / "build" / "arenes.json")
    args = parser.parse_args()
    if args.tours <= 0 or len(set(args.graines)) != len(args.graines):
        parser.error("Il faut un nombre de tours positif et des graines distinctes.")
    v0 = asyncio.run(executer_arenes(args.graines, args.tours, Agent))
    candidat = asyncio.run(executer_arenes(args.graines, args.tours, AgentCandidat))
    ecarts = {nom: candidat["episodes"][nom]["score_normalise"] - e["score_normalise"]
              for nom, e in v0["episodes"].items()}
    rapport = {"mode": "arenes_originales", "graines": args.graines, "tours_par_episode": args.tours,
               "v0": v0, "candidat": candidat, "ecarts": ecarts,
               "delta_moyenne": candidat["moyenne_normalisee"] - v0["moyenne_normalisee"]}
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Arènes {len(ecarts)} épisodes par agent. v0 {v0['moyenne_normalisee']:.4f}, "
          f"candidat {candidat['moyenne_normalisee']:.4f}, delta {rapport['delta_moyenne']:+.4f}.")
    if v0["actions_refusees"] or candidat["actions_refusees"]:
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
