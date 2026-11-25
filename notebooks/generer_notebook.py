"""Genere un notebook Kaggle autonome ecrivant /kaggle/working/agent.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent import VERSION_AGENT
from harnais_local.chargeur import RACINE

CELLULE_SETUP = """import os, sys
from pathlib import Path

root = Path('/kaggle/input')
proto = next(root.rglob('gga/protocol.py'), None)
if proto is not None:
    harness = proto.parents[1]
    if str(harness) not in sys.path:
        sys.path.insert(0, str(harness))
    os.environ.setdefault('GGA_ROOT', str(harness))
print('Environnement GGA pret, Python', sys.version.split()[0])
"""

CELLULE_SOUMISSION = """from pathlib import Path
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

Path('/kaggle/working/agent.py').write_text(AGENT_CODE, encoding='utf-8')
GGAInferenceServer().run()
"""


def assembler_code_agent(racine: Path = RACINE) -> str:
    """Assemble agent/protocole.py et agent/agent.py en un fichier autonome."""
    protocole_src = (racine / "agent" / "protocole.py").read_text(encoding="utf-8")
    agent_lignes = (racine / "agent" / "agent.py").read_text(encoding="utf-8").splitlines()

    filtre_agent: list[str] = []
    ignorer_bloc = False
    for ligne in agent_lignes:
        if ligne.startswith("from agent.protocole import"):
            if "(" in ligne and ")" not in ligne:
                ignorer_bloc = True
            continue
        if ignorer_bloc:
            if ")" in ligne:
                ignorer_bloc = False
            continue
        filtre_agent.append(ligne)

    entete = (
        '"""Agent de soumission autonome pour GGA (Matteo Biyikli & Ajwad Daiki)."""\n'
    )
    corps_agent = "\n".join(filtre_agent).lstrip()
    return f"{entete}\n{protocole_src.rstrip()}\n\n\n{corps_agent.rstrip()}\n"


def construire_notebook(racine: Path = RACINE) -> dict[str, Any]:
    """Construit un document nbformat 4.4 valide pour Kaggle."""
    code_agent = assembler_code_agent(racine)
    cellule_agent = f"AGENT_CODE = {code_agent!r}\n"

    def _cellule(cid: str, source: str) -> dict[str, Any]:
        return {
            "id": cid,
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source,
        }

    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "kaggle": {
                "accelerator": "nvidiaRtxPro6000",
                "isInternetEnabled": False,
                "isGpuEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "cells": [
            _cellule("gga-setup", CELLULE_SETUP),
            _cellule("gga-agent", cellule_agent),
            _cellule("gga-serve", CELLULE_SOUMISSION),
        ],
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sortie",
        type=Path,
        default=RACINE / "build" / f"soumission_gga_{VERSION_AGENT}.ipynb",
    )
    args = parser.parse_args()
    nb = construire_notebook(RACINE)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Notebook genere ({VERSION_AGENT}): {args.sortie}")


if __name__ == "__main__":
    principal()
