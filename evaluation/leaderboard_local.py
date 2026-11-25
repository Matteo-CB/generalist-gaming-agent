"""Comparaison appariée de révisions GGA sur les mêmes épisodes et budgets."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import zipfile
from functools import lru_cache
from pathlib import Path

from agent.candidat_phase4 import AgentPhase4
from evaluation.arenes import executer_arenes
from evaluation.navigateur import executer_banc_navigateur
from harnais_local.chargeur import RACINE, resoudre_donnees


REFERENCE = "12de028f8d74ad853d47efee0ac0d726a9deda80"


@lru_cache(maxsize=1)
def charger_acteur_077():
    # Ce ZIP contient exclusivement des fichiers suivis à une révision d'équipe fixée.
    archive = subprocess.check_output(["git", "archive", "--format=zip", REFERENCE], cwd=RACINE)
    with tempfile.TemporaryDirectory(prefix="gga-reference-") as temporaire, zipfile.ZipFile(io.BytesIO(archive)) as z:
        racine = Path(temporaire)
        z.extractall(racine)
        assembleur = types.ModuleType("assembleur_gga_077")
        chemin = racine / "notebooks" / "generer_notebook.py"
        exec(compile(chemin.read_bytes(), str(chemin), "exec"), vars(assembleur))
        code = assembleur.assembler_code_agent(racine, candidat=True)
    module = types.ModuleType("acteur_gga_077")
    sys.modules[module.__name__] = module
    exec(compile(code, "acteur_gga_077.py", "exec"), vars(module))
    return module.Agent, hashlib.sha256(code.encode("utf-8")).hexdigest()


def comparaison(resultats):
    historique, candidat = resultats["12de028"], resultats["phase4"]
    if historique.keys() != candidat.keys():
        raise ValueError("Les épisodes comparés doivent être exactement appariés.")
    ecarts = {}
    for episode, reference in historique.items():
        nouveau = candidat[episode]
        if reference.get("minutes") != nouveau.get("minutes"):
            raise ValueError(f"Budget différent sur {episode}.")
        a, b = reference["score_normalise"], nouveau["score_normalise"]
        ecarts[episode] = {
            "reference": a, "phase4": b, "delta": b - a if a is not None and b is not None else None,
            "decisions_reference": reference.get("tours"), "decisions_phase4": nouveau.get("tours"),
        }
    return ecarts


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("navigateur", "synthetique"), required=True)
    p.add_argument("--graines", nargs="+", type=int, required=True)
    p.add_argument("--minutes", type=float)
    p.add_argument("--tours", type=int, default=180)
    p.add_argument("--sortie", required=True, type=Path)
    a = p.parse_args()
    if os.environ.get("GGA_MODELE"):
        p.error("Ce banc local compare les acteurs CPU avec le même budget, hors coach Gemma.")
    if len(set(a.graines)) != len(a.graines):
        p.error("Les graines doivent être distinctes.")
    resoudre_donnees()
    fabrique, empreinte = charger_acteur_077()
    variantes = {"12de028": fabrique, "phase4": AgentPhase4}
    mesures = {}
    if a.mode == "navigateur":
        for graine in a.graines:
            os.environ["GGA_SEED"] = str(graine)
            mesures[graine] = {
                nom: executer_banc_navigateur(a.minutes, construire_agent=construire, version=nom)
                for nom, construire in variantes.items()
            }
        donnees = {nom: {f"{graine}:{jeu}": episode for graine, versions in mesures.items()
                         for jeu, episode in versions[nom]["jeux"].items()} for nom in variantes}
    else:
        mesures = {nom: asyncio.run(executer_arenes(a.graines, a.tours, construire))
                   for nom, construire in variantes.items()}
        donnees = {nom: valeur["episodes"] for nom, valeur in mesures.items()}
    rapport = {
        "mode": a.mode, "coach": False, "graines": a.graines,
        "reference_git": REFERENCE, "reference_code_autonome_sha256": empreinte,
        "reference_officielle": {"ref": 58860322, "score": .077},
        "appariement": comparaison(donnees), "mesures": mesures,
    }
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
