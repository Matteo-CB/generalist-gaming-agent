"""Ablations appariées de l'état visuel partagé à partir de captures RGB uniquement."""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw

from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase8_minimale import phase8_minimale
from agent.capacites_visuelles_phase8 import capacites_phase8
from agent.etat_partage_phase9 import candidat_partage_phase9, ndimage
from agent.grille_marquage_phase8 import GrilleAvecMarquage
from agent.protocole import Observation
from evaluation.navigateur import quantiles_ms
from evaluation.phase6_generalisations import MondeTerrain
from evaluation.revisions_phase8 import revision_phase8


def phase8_exportee():
    return capacites_phase8(phase8_minimale(AgentPhase6), fabrique_revelation=GrilleAvecMarquage)


class MondeMetamorphique(MondeTerrain):
    def __init__(self, famille, transformation, graine):
        super().__init__(famille, "losange", False, graine)
        self.transformation = transformation

    def observer(self, derniere):
        originale = super().observer(derniere)
        with Image.open(io.BytesIO(originale.image)) as lue:
            image = lue.convert("RGB")
        w, h = image.size
        qualite = 86
        if self.transformation == "palette_jpeg":
            a = np.asarray(image)
            image = Image.fromarray(a[:, :, [2, 0, 1]].copy())
            qualite = 27
        if self.transformation == "texture_resolution":
            image = image.resize((w * 3 // 4, h * 3 // 4), Image.Resampling.BILINEAR)
            x = np.asarray(image, dtype=np.int16)
            jj, ii = np.indices(x.shape[:2])
            image = Image.fromarray(np.clip(x + (9 * ((ii // 3 + jj // 5) % 2))[:, :, None], 0, 255).astype(np.uint8))
            qualite = 50
        if self.transformation == "occultation_hud":
            d = ImageDraw.Draw(image)
            cote = .06 if self.pas % 6 < 3 else .78
            d.text((w * cote, h * .02), "HUD " + str(self.pas), fill=(211, 211, 211))
            if self.pas % 19 == 12:
                x, y = (self.pos + self.decalage_image) * (w, h)
                d.rectangle((x - 6, y - 6, x + 6, y + 6), fill=self.noir)
        b = io.BytesIO()
        image.save(b, format="JPEG", quality=qualite)
        return Observation(b.getvalue(), originale.elapsed_s, last_action=derniere,
                           info={**originale.info, "width": image.width, "height": image.height,
                                 "description": "Guide the object you control to the marked destination."})


def episode(spec, agent, budget):
    from time import perf_counter
    from agent.commandes import FLECHES
    monde = MondeMetamorphique(*spec)
    initiale = monde.distance()
    distances, latences = [], []
    precedente = {}
    succes = False
    refus = 0
    for _ in range(budget):
        obs = monde.observer(precedente)
        tic = perf_counter()
        action = agent.step(obs, [])
        latences.append((perf_counter() - tic) * 1000)
        cle = action.params.get("key") if action.tool == "press_key" else None
        valide = cle in FLECHES if action.tool == "press_key" else action.tool in {"skip", "wait"}
        refus += int(not valide)
        precedente = {"tool": action.tool, "ok": valide}
        succes = monde.agir(cle if valide else None)
        distances.append(monde.distance())
        if succes:
            break
    etat = getattr(agent, "etat_partage", None)
    score = 1. if succes else float(np.clip(1. - min(distances) / initiale, 0., .999))
    return {"score": score, "succes": succes, "refus": refus, "decisions": len(latences),
            "latences_ms": quantiles_ms(latences), "identification": etat.identification if etat else None,
            "substitutions": etat.appliquees if etat else 0}


def resumer(sequences):
    groupes = defaultdict(list)
    modes = sequences[0]["mesures"]
    for s in sequences:
        groupes[s["famille"]].append(s)
    rng = np.random.default_rng(798119)
    recap = {}
    for nom in modes:
        scores = [s["mesures"][nom] for s in sequences]
        echantillons = defaultdict(list)
        for s in sequences:
            m = s["mesures"]
            echantillons[(s["famille"], s["graine"])].append(m[nom]["score"] - m["phase8"]["score"])
        delta = np.asarray([fmean(x) for x in echantillons.values()])
        boots = rng.choice(delta, size=(8000, len(delta)), replace=True).mean(axis=1)
        recap[nom] = {
            "score": fmean(e["score"] for e in scores), "reussites": sum(e["succes"] for e in scores),
            "echecs_complets": sum(e["score"] == 0 for e in scores), "refus": sum(e["refus"] for e in scores),
            "predictions_appliquees": sum(e["substitutions"] for e in scores),
            "episodes_identifies": sum(e["identification"] is not None for e in scores),
            "delta_phase8": float(delta.mean()), "ic95_delta": np.quantile(boots, (.025, .975)).tolist(),
            "scores_par_famille": {f: fmean(s["mesures"][nom]["score"] for s in lot) for f, lot in groupes.items()},
        }
    return recap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lot", choices=("developpement", "confirmation"), required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    if ndimage is None:
        parser.error("SciPy est nécessaire aux ablations de perception. Installer requirements-recherche.txt.")
    protocole = json.loads(Path(__file__).with_name("protocole_phase9_rgb.json").read_text(encoding="utf-8-sig"))
    lot = protocole[args.lot]
    base = phase8_exportee()
    champion, empreinte = revision_phase8("champion")
    acteurs = {
        "champion": champion, "phase8": base,
        "historique": candidat_partage_phase9(base, segmentation="historique", methode_roles="historique"),
        "direct": candidat_partage_phase9(base, mode="direct", methode_roles="historique"),
        "sans_memoire": candidat_partage_phase9(base, memoire=False, methode_roles="historique"),
        "robuste": candidat_partage_phase9(base, methode_roles="historique"),
    }
    resultats = []
    for famille in lot["familles"]:
        for graine in lot["graines"]:
            for transformation in lot["perturbations"]:
                spec = famille, transformation, graine
                mesures = {nom: episode(spec, classe(), protocole["budget_decisions"]) for nom, classe in acteurs.items()}
                resultats.append({"famille": famille, "graine": graine, "perturbation": transformation, "mesures": mesures})
            print(f"{args.lot} {famille} {graine}", flush=True)
    bilan = {"lot": args.lot, "empreinte_champion": empreinte, "episodes": resultats, "recap": resumer(resultats)}
    args.sortie.write_text(json.dumps(bilan, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
