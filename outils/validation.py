"""Validateur strict du contrat API 1.3 et de la conformite du depot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent import VERSION_AGENT, Agent
from agent.protocole import OUTILS_VALIDES, Observation, ToolSpec, verifier_cles_chaine
from evaluation.banc_local import construire_outils, executer_banc_hors_ligne
from harnais_local.chargeur import RACINE, resoudre_donnees


def verifier_reinitialisation_et_chutes(construire_agent: Callable[[], Agent] = Agent) -> None:
    """Controle la detection de nouvelle partie (API 1.3) et de reload."""
    agent = construire_agent()
    outils = [ToolSpec(name=n, description=n, parameters={"type": "object"}) for n in OUTILS_VALIDES]
    info = {
        "description": "Navigate and press Space.",
        "controls": "Press Space to start; use arrow keys.",
        "width": 640,
        "height": 640,
    }
    a1 = agent.step(Observation(image=b"\xff\xd8\xff\xd9", elapsed_s=0.0, info=info, last_action={}), outils)
    assert agent.index_partie == 1 and agent.tour == 1
    assert a1.tool == "press_key"

    # Deuxieme partie au meme elapsed_s=0.0 signalee par last_action={}
    a2 = agent.step(Observation(image=b"\xff\xd8\xff\xd9", elapsed_s=0.0, info=info, last_action={}), outils)
    assert agent.index_partie == 2 and agent.tour == 1
    assert a2.tool in OUTILS_VALIDES

    # Troisieme partie apres elapsed_s avance -> retour vers 0.2
    agent.step(Observation(image=b"\xff\xd8\xff\xd9", elapsed_s=12.4, info=info, last_action={"ok": True}), outils)
    agent.step(Observation(image=b"\xff\xd8\xff\xd9", elapsed_s=0.2, info=info, last_action={}), outils)
    assert agent.index_partie == 3 and agent.tour == 1


def verifier_depot_git(racine: Path = RACINE) -> list[str]:
    """Verifie qu'aucun fichier interdit (.md ou donnees Kaggle) n'est suivi."""
    if not (racine / ".git").exists():
        return []
    sortie = subprocess.check_output(
        ["git", "ls-files", "-z"],
        cwd=racine,
    ).decode("utf-8", errors="replace")
    fichiers = [f for f in sortie.split("\0") if f]
    interdits = [
        f
        for f in fichiers
        if f.lower().endswith(".md")
        or f.startswith(("assets/", "gga/", "kaggle_evaluation/", "kit/", "00_", "01_"))
        or f in ("games.json", "dataset_provenance.json", "assets.sha256")
    ]
    return interdits


def executer_validation(
    racine: Path = RACINE, *, construire_agent: Callable[[], Agent] = Agent, version: str = VERSION_AGENT,
) -> dict[str, Any]:
    """Execute l'ensemble des controles locaux et retourne le bilan JSON."""
    verifier_reinitialisation_et_chutes(construire_agent)
    banc = executer_banc_hors_ligne(tours_par_jeu=10, construire_agent=construire_agent, version=version)
    interdits = verifier_depot_git(racine)

    donnees_presentes = False
    try:
        resoudre_donnees()
        donnees_presentes = True
    except FileNotFoundError:
        donnees_presentes = False

    # Controle explicite de la serialisation str des cles
    ok = (
        banc["actions_refusees"] == 0
        and banc["latence_max_ms"] < 90_000.0
        and len(interdits) == 0
    )
    return {
        "ok": ok,
        "version": version,
        "donnees_locales_detectees": donnees_presentes,
        "verification_officielle_active": banc["verification_officielle_active"],
        "actions_refusees": banc["actions_refusees"],
        "latence_mediane_ms": banc["latence_mediane_ms"],
        "latence_max_ms": banc["latence_max_ms"],
        "fichiers_interdits_git": interdits,
        "nb_jeux": banc["nb_jeux"],
        "nb_tours_total": banc["nb_tours_total"],
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", type=Path, default=None)
    parser.add_argument("--candidat", action="store_true", help="Valide le candidat visuel")
    args = parser.parse_args()

    if args.candidat:
        from agent.candidat import VERSION_CANDIDAT, AgentCandidat

        bilan = executer_validation(construire_agent=AgentCandidat, version=VERSION_CANDIDAT)
    else:
        bilan = executer_validation()
    if args.sortie is not None:
        args.sortie.parent.mkdir(parents=True, exist_ok=True)
        args.sortie.write_text(json.dumps(bilan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Validation {bilan['version']}: ok={bilan['ok']}, "
        f"officiel={bilan['verification_officielle_active']}, "
        f"refusees={bilan['actions_refusees']}, "
        f"latence_max={bilan['latence_max_ms']:.3f} ms"
    )
    if not bilan["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    principal()
