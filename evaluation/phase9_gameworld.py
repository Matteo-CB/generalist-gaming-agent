"""Diagnostic mural apparié sur des jeux indépendants GameWorld."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from agent.etat_partage_phase9 import candidat_partage_phase9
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
    champion, empreinte = revision_phase8("champion")
    phase8 = phase8_exportee()
    phase9 = candidat_partage_phase9(phase8, segmentation=a.segmentation)
    artistes = {"champion": lambda _: champion().step, "phase8": lambda _: phase8().step,
                "phase9": lambda _: phase9().step}
    os.chdir(source)
    sys.path.insert(0, str(source))
    lot = []
    for j, (jeu, tache, graine, famille) in enumerate(protocole["cas"]):
        for i in range(protocole["repetitions"]):
            ordre = protocole["acteurs"][::(-1 if (i + j) % 2 else 1)]
            resultats = {"jeu": jeu, "tache": tache, "famille": famille, "repetition": i}
            episodes, erreurs = [], {}
            for essais in ([nom] for nom in ordre) if protocole.get("isoler_acteurs") else [ordre]:
                try:
                    banc = asyncio.run(mesurer(
                        source, jeu, [graine], protocole["budget_decisions"], [tache], essais,
                        a.port, True, True, artistes, horloge=True, discipline=True, souris=True,
                        cadence_s=protocole["cadence_s"], objectif_public=True))
                    episodes.extend(banc["episodes"])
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
