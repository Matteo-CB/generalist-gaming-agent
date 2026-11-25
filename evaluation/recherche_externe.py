"""Test externe du transfert vers la mécanique de momentum de MountainCar."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agent.candidat import AgentCandidat
from agent.protocole import Observation
from agent.reflexes_recherche import COULEURS, Politique, ReflexeVisuel
from evaluation.recherche_environnements import OUTILS, entree_action


def observer(position: float, temps: int, dernier: dict) -> Observation:
    image = Image.new("RGB", (160, 120), "#1c2434")
    dessin = ImageDraw.Draw(image)
    x = 13 + (position + 1.2) / 1.8 * 134
    dessin.ellipse((129, 53, 143, 67), outline=COULEURS["orange"], width=3)
    dessin.ellipse((x - 6, 54, x + 6, 66), fill=COULEURS["cyan"])
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG")
    info = {
        "width": 160, "height": 120, "controls": "Move with the arrow keys.",
        "description": "You are the cyan disc. Reach the orange ring. Build momentum to climb the hill.",
    }
    return Observation(image=tampon.getvalue(), elapsed_s=temps / 5, info=info, last_action=dernier)


def mesurer_externe(rapport: dict) -> dict:
    import gymnasium as gym

    politiques = rapport["configurations_arretees"]
    fabriques = {nom: lambda p=p: ReflexeVisuel(Politique.lire(p)) for nom, p in politiques.items()}
    fabriques["candidat_visuel_existant"] = lambda: AgentCandidat(vision_reactive=True, navigation_visuelle=True)
    resultats = {}
    for nom, fabrique in fabriques.items():
        mesures = []
        for graine in (6187, 6197, 6221, 6229, 6247):
            env = gym.make("MountainCarContinuous-v0", max_episode_steps=200)
            try:
                obs, _ = env.reset(seed=graine)
                agent = fabrique()
                recompense, dernier, refus = 0.0, {}, 0
                for tour in range(200):
                    observation = observer(float(obs[0]), tour, dernier)
                    action = agent.step(observation, OUTILS)
                    direction, ok = entree_action(action, False)
                    refus += not ok
                    obs, r, fini, tronque, _ = env.step(direction[:1].astype("float32"))
                    recompense += r
                    dernier = {"ok": bool(ok), "tool": action.tool}
                    if fini or tronque:
                        break
                mesures.append({"graine": graine, "reussite": fini, "recompense": recompense, "refus": refus})
            finally:
                env.close()
        resultats[nom] = mesures
    plafond = []
    for graine in (6187, 6197, 6221, 6229, 6247):
        env = gym.make("MountainCarContinuous-v0", max_episode_steps=200)
        try:
            etat, _ = env.reset(seed=graine)
            for _ in range(200):
                direction = np.array([1.0 if etat[1] > 0 else -1.0], dtype=np.float32)
                etat, _, fini, tronque, _ = env.step(direction)
                if fini or tronque:
                    break
            plafond.append({"graine": graine, "reussite": fini})
        finally:
            env.close()
    return {
        "environnement": "Gymnasium/MountainCarContinuous-v0",
        "version_gymnasium": gym.__version__, "observations_agent": "visualisation RGB de la position observée",
        "resultats": resultats, "temoin_positif_avec_vitesse_oracle": plafond,
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rapport", required=True, type=Path)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    resultat = mesurer_externe(json.loads(args.rapport.read_text(encoding="utf-8")))
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(resultat, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for nom, essais in resultat["resultats"].items():
        print(nom, sum(e["reussite"] for e in essais), "/", len(essais))


if __name__ == "__main__":
    principal()
