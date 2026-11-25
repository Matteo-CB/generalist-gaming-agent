"""Diagnostic mural apparié sur des jeux indépendants GameWorld."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from agent.etat_partage_phase9 import candidat_partage_phase9
from agent.roles_causaux import cv2
from evaluation.phase4_gameworld import mesurer
from evaluation.phase7_gameworld import agreger
from evaluation.phase9_rgb import phase8_exportee
from evaluation.revisions_phase8 import revision_phase8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path)
    p.add_argument("--segmentation", choices=("historique", "contraste"), required=True)
    p.add_argument("--protocole", type=Path, default=Path(__file__).with_name("protocole_phase9_gameworld.json"))
    p.add_argument("--port", type=int, default=8754)
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    protocole = json.loads(a.protocole.read_text(encoding="utf-8-sig"))
    if cv2 is None and {"roles_flux", "roles_actifs", "roles_exploration"}.intersection(protocole["acteurs"]):
        p.error("Installer OpenCV pour mesurer les bras avec flux optique.")
    champion, empreinte = revision_phase8("champion")
    phase8 = phase8_exportee()
    classes = {"champion": champion, "phase8": phase8}
    reglages = {"phase9": {"methode_roles": "historique"}, "roles": {},
                "roles_sans_camera": {"camera": "aucune"}, "roles_flux": {"camera": "flux"},
                "roles_actifs": {"camera": "flux", "causal_actif": True},
                "roles_exploration": {"camera": "flux", "exploration": True}}
    for nom, options in reglages.items():
        classes[nom] = candidat_partage_phase9(phase8, segmentation=a.segmentation, **options)
    os.chdir(source)
    sys.path.insert(0, str(source))
    lot = []
    for j, (jeu, tache, graine, famille) in enumerate(protocole["cas"]):
        for i in range(protocole["repetitions"]):
            ordre = protocole["acteurs"][::(-1 if (i + j) % 2 else 1)]
            resultats = {"jeu": jeu, "tache": tache, "famille": famille, "repetition": i}
            episodes, erreurs = [], {}
            for essais in ([nom] for nom in ordre) if protocole.get("isoler_acteurs") else [ordre]:
                acteurs = {}
                def construire(nom):
                    def politique(_):
                        acteurs[nom] = classes[nom]()
                        return acteurs[nom].step
                    return politique
                artistes = {nom: construire(nom) for nom in essais}
                try:
                    banc = asyncio.run(mesurer(
                        source, jeu, [graine], protocole["budget_decisions"], [tache], essais,
                        a.port, True, True, artistes, horloge=True, discipline=True, souris=True,
                        cadence_s=protocole["cadence_s"], objectif_public=True))
                    episodes.extend(banc["episodes"])
                    for e in banc["episodes"]:
                        etat = getattr(acteurs[e["politique"]], "etat_partage", None)
                        if etat is not None:
                            e.update(couverture_partage=dict(etat.couverture), sondes=etat.sondes,
                                     substitutions=etat.appliquees, identification=etat.identification)
                except (RuntimeError, ValueError, KeyError) as exc:
                    erreurs[",".join(essais)] = str(exc).splitlines()[0][:250]
                    print(jeu, tache, erreurs, flush=True)
            if erreurs:
                resultats.update(erreurs=erreurs, episodes_non_apparies=episodes)
            else:
                resultats["banc"] = {**banc, "episodes": episodes}
            lot.append(resultats)
            bilan = {"empreinte_champion": empreinte, "segmentation": a.segmentation, "protocole": protocole,
                     "cas": lot, "recap": agreger(lot, protocole["acteurs"])}
            sortie.write_text(json.dumps(bilan, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
