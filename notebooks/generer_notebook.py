"""Genere un notebook Kaggle autonome ecrivant /kaggle/working/agent.py."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

from agent import VERSION_AGENT
from harnais_local.chargeur import RACINE

CELLULE_SETUP = """import os, sys, time
from pathlib import Path

debut_demarrage = time.perf_counter()
montages = [
    Path('/kaggle/input/competitions/generalist-gaming-agent'),
    Path('/kaggle/input/generalist-gaming-agent'),
]
if os.environ.get('GGA_ROOT'):
    montages.insert(0, Path(os.environ['GGA_ROOT']))
harness = next((p for p in montages if (p / 'gga' / 'protocol.py').is_file()), None)
if harness is None:
    raise FileNotFoundError("Monter les donnees de la competition Generalist Gaming Agent.")
sys.path.insert(0, str(harness))
os.environ['GGA_ROOT'] = str(harness)
print('Environnement GGA pret, Python', sys.version.split()[0])
"""

CELLULE_SOUMISSION = """from pathlib import Path
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

Path('/kaggle/working/agent.py').write_text(AGENT_CODE, encoding='utf-8')
serveur = GGAInferenceServer()
print(f'Demarrage notebook et agent: {time.perf_counter() - debut_demarrage:.3f} s', flush=True)
serveur.run()
"""

DIAGNOSTIC_GPU = """import torch
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    libre, total = torch.cuda.mem_get_info(0)
    gio = 1024 ** 3
    print(f'GPU GGA {gpu.name}; total={total / gio:.2f} Gio; '
          f'occupee={(total - libre) / gio:.2f} Gio; '
          f'pic_torch={torch.cuda.max_memory_reserved(0) / gio:.2f} Gio', flush=True)
"""

CELLULE_MODELE = """import importlib.util, subprocess

racine_modele = Path(os.environ.setdefault('GGA_MODELE', {modele}))
if not (racine_modele / 'config.json').is_file():
    poids = next(racine_modele.rglob('config.json'), None)
    if poids is None:
        raise FileNotFoundError(f'Attacher le modele local sous {{racine_modele}}.')
    os.environ['GGA_MODELE'] = str(poids.parent)
if importlib.util.find_spec('compressed_tensors') is None:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links',
         str(harness / 'kit' / 'wheels'), 'compressed-tensors'], check=True,
    )
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('GGA_PREFETCH', '1')
os.environ.setdefault('GGA_DEQUANTIFIER', '1')
os.environ.setdefault('GGA_PROMPT_LOOKUP', '1')
"""


def _corps_module(chemin: Path) -> str:
    source = chemin.read_text(encoding="utf-8")
    module = ast.parse(source)
    lignes = source.splitlines(keepends=True)
    docstring = module.body[0] if ast.get_docstring(module) is not None else None
    for instruction in reversed(module.body):
        if instruction is docstring or (
            isinstance(instruction, ast.ImportFrom)
            and instruction.module in {
                "__future__", "agent.protocole", "agent.agent", "agent.vision_locale", "agent.candidat",
                "agent.candidat_phase3", "agent.interception_visuelle",
                "agent.candidat_phase4", "agent.commandes", "agent.controleurs_acgx",
                "agent.dynamiques_causales", "agent.suivi_causal",
                "agent.candidat_phase5", "agent.appuis_visuels", "agent.banque_adaptative",
                "agent.competence_terrain", "agent.planification_terrain", "agent.scene_causale",
                "agent.dynamique_temporelle", "agent.perception_dynamique", "agent.planification_multihorizon",
                "agent.candidat_phase6", "agent.commandes_phase7", "agent.combat_visuel", "agent.roles_scene",
                "agent.portefeuille_phase8",
                "agent.candidat_phase8_minimale",
                "agent.capacites_visuelles_phase8", "agent.grille_marquage_phase8", "agent.etat_partage_phase9",
                "agent.roles_causaux",
                "agent.vlm_phase10",
            }
        ):
            del lignes[instruction.lineno - 1 : instruction.end_lineno]
    return "".join(lignes).strip()


def assembler_code_agent(
    racine: Path = RACINE, *, candidat: bool = False, vision_reactive: bool = False,
    navigation_visuelle: bool = False, phase3: bool = False, phase4: bool = False, phase5: bool = False,
    phase6: bool = False, phase7: bool = False, phase8: bool = False,
    phase8_minimale: bool = False,
) -> str:
    """Assemble le protocole et les modules de l'agent en un fichier autonome."""
    phase7 = phase7 or phase8
    if phase8_minimale and (phase7 or phase8):
        raise ValueError("La variante Phase 8 minimale dérive exclusivement de la Phase 6.")
    phase6 = phase6 or phase7 or phase8_minimale
    phase5 = phase5 or phase6
    phase4 = phase4 or phase5
    phase3 = phase3 or phase4
    if (vision_reactive or navigation_visuelle or phase3) and not candidat:
        raise ValueError("Les options de vision sont réservées au candidat visuel.")
    dossier = racine / "agent"
    modules = [(dossier / "protocole.py").read_text(encoding="utf-8").rstrip(), _corps_module(dossier / "agent.py")]
    if candidat:
        modules.extend((
            "Baseline = Agent", _corps_module(dossier / "vision_locale.py"),
            _corps_module(dossier / "candidat.py"),
        ))
        classe = "AgentCandidat"
        if phase3:
            for nom in ("dynamique_temporelle", "perception_dynamique", "planification_multihorizon", "candidat_phase3"):
                modules.append(_corps_module(dossier / f"{nom}.py"))
            classe = "AgentPhase3"
        if phase4:
            for nom in ("interception_visuelle", "candidat_phase4"):
                modules.append(_corps_module(dossier / f"{nom}.py"))
            classe = "AgentPhase4"
        if phase5:
            for nom in ("commandes", "suivi_causal", "dynamiques_causales", "controleurs_acgx", "candidat_phase5"):
                modules.append(_corps_module(dossier / f"{nom}.py"))
            classe = "AgentPhase5"
        if phase6:
            for nom in ("scene_causale", "banque_adaptative", "planification_terrain", "competence_terrain",
                        "appuis_visuels", "candidat_phase6"):
                modules.append(_corps_module(dossier / f"{nom}.py"))
            classe = "AgentPhase6"
        if phase7:
            for nom in ("commandes_phase7", "combat_visuel", "roles_scene", "candidat_phase7"):
                modules.append(_corps_module(dossier / f"{nom}.py"))
            classe = "AgentPhase7"
        if phase8:
            modules.extend(_corps_module(dossier / f"{nom}.py") for nom in ("portefeuille_phase8", "candidat_phase8"))
            classe = "AgentPhase8"
        if phase8_minimale:
            modules.extend(_corps_module(dossier / f"{nom}.py")
                           for nom in ("commandes_phase7", "candidat_phase8_minimale"))
            modules.append("AgentPhase8Minimal = phase8_minimale(AgentPhase6)")
            classe = "AgentPhase8Minimal"
        options = []
        if vision_reactive:
            options.append("vision_reactive=True")
        if navigation_visuelle:
            options.append("navigation_visuelle=True")
        if phase3:
            options = [f"vision_reactive={vision_reactive}", f"navigation_visuelle={navigation_visuelle}"]
        if options:
            modules.append(
                f"class Agent({classe}):\n"
                "    def __init__(self):\n"
                f"        super().__init__({', '.join(options)})"
            )
        else:
            modules.append(f"Agent = {classe}")
    code = "\n\n\n".join(modules) + "\n"
    compile(code, "agent.py", "exec")
    return code


def construire_notebook(
    racine: Path = RACINE, *, candidat: bool = False, modele_kaggle: str | None = None,
    vision_reactive: bool = False, navigation_visuelle: bool = False, phase3: bool = False, phase4: bool = False,
    phase5: bool = False, phase6: bool = False, phase7: bool = False, phase8: bool = False,
    phase8_minimale: bool = False,
) -> dict[str, Any]:
    """Construit un document nbformat 4.5 valide pour Kaggle."""
    if modele_kaggle and not candidat:
        raise ValueError("Le modèle est réservé au candidat visuel.")
    code_agent = assembler_code_agent(
        racine, candidat=candidat, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle,
        phase3=phase3, phase4=phase4, phase5=phase5, phase6=phase6, phase7=phase7, phase8=phase8,
        phase8_minimale=phase8_minimale,
    )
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

    cellules = [_cellule("gga-setup", CELLULE_SETUP)]
    if modele_kaggle:
        cellules.append(_cellule("gga-modele", CELLULE_MODELE.format(modele=repr(modele_kaggle))))
    demarrage = CELLULE_SOUMISSION
    if (phase3 or phase4 or phase5 or phase6 or phase7 or phase8 or phase8_minimale) and modele_kaggle:
        demarrage = demarrage.replace("serveur.run()", DIAGNOSTIC_GPU + "serveur.run()")
    cellules.extend((_cellule("gga-agent", cellule_agent), _cellule("gga-serve", demarrage)))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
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
        "cells": cellules,
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sortie",
        type=Path,
    )
    parser.add_argument("--candidat", action="store_true", help="Genere le notebook du candidat visuel")
    parser.add_argument("--vision-reactive", action="store_true", help="Active le pointage expérimental")
    parser.add_argument("--navigation-visuelle", action="store_true", help="Active la navigation expérimentale")
    parser.add_argument("--phase3", action="store_true", help="Active le contrôle temporel à déclenchement visuel")
    parser.add_argument("--phase4", action="store_true", help="Active l'interception visuelle et le contrôle temporel")
    parser.add_argument("--phase5", action="store_true", help="Active le candidat causal ACG-X")
    parser.add_argument("--phase6", action="store_true", help="Active ACG-X 2.0 et les surfaces d'appui")
    parser.add_argument("--phase7", action="store_true", help="Active ACG-X 3.0 et le masquage des commandes")
    parser.add_argument("--phase8", action="store_true", help="Active ACG-X 4.0 et le portefeuille de compétences")
    parser.add_argument("--phase8-minimale", action="store_true", help="Trajectoire libre et masque sur la Phase 6")
    parser.add_argument("--modele-kaggle", metavar="CHEMIN", help="Chemin du modele visuel monte hors ligne")
    args = parser.parse_args()
    if args.modele_kaggle and not args.candidat:
        parser.error("--modele-kaggle requiert --candidat")
    if args.vision_reactive and not args.candidat:
        parser.error("--vision-reactive requiert --candidat")
    if args.navigation_visuelle and not args.candidat:
        parser.error("--navigation-visuelle requiert --candidat")
    if args.phase3 and not args.candidat:
        parser.error("--phase3 requiert --candidat")
    if args.phase4 and not args.candidat:
        parser.error("--phase4 requiert --candidat")
    if args.phase5 and not args.candidat:
        parser.error("--phase5 requiert --candidat")
    if args.phase6 and not args.candidat:
        parser.error("--phase6 requiert --candidat")
    if args.phase7 and not args.candidat:
        parser.error("--phase7 requiert --candidat")
    if args.phase8_minimale and (not args.candidat or args.phase7 or args.phase8):
        parser.error("--phase8-minimale requiert --candidat et la base Phase 6")
    if args.phase8 and not args.candidat:
        parser.error("--phase8 requiert --candidat")
    nb = construire_notebook(
        candidat=args.candidat, modele_kaggle=args.modele_kaggle, vision_reactive=args.vision_reactive,
        navigation_visuelle=args.navigation_visuelle, phase3=args.phase3, phase4=args.phase4, phase5=args.phase5,
        phase6=args.phase6, phase7=args.phase7, phase8=args.phase8, phase8_minimale=args.phase8_minimale,
    )
    version = "candidat-visuel" if args.candidat else VERSION_AGENT
    if args.vision_reactive:
        version += "-reactif"
    if args.navigation_visuelle:
        version += "-navigation"
    if args.phase8_minimale:
        version += "-phase8-minimale"
    elif args.phase8:
        version += "-phase8"
    elif args.phase7:
        version += "-phase7"
    elif args.phase6:
        version += "-phase6"
    elif args.phase5:
        version += "-phase5"
    elif args.phase4:
        version += "-phase4"
    elif args.phase3:
        version += "-phase3"
    sortie = args.sortie or RACINE / "build" / f"soumission_gga_{version}.ipynb"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Notebook genere ({version}): {sortie}")


if __name__ == "__main__":
    principal()
