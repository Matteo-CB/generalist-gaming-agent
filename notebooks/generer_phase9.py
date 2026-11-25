"""Assemble et prépare un notebook d'étalonnage privé Phase 9 à partir du modèle qualifié."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from notebooks.generer_notebook import _corps_module, assembler_code_agent


def assembler_phase9(*, segmentation="contraste", mode="robuste", memoire=True,
                    methode_roles="historique", camera="mediane"):
    base = assembler_code_agent(candidat=True, vision_reactive=True, navigation_visuelle=True, phase8_minimale=True)
    sections = [base]
    racine = Path(__file__).resolve().parent.parent / "agent"
    for nom in ("capacites_visuelles_phase8", "grille_marquage_phase8", "roles_scene",
                "roles_causaux", "etat_partage_phase9"):
        sections.append(_corps_module(racine / (nom + ".py")))
    sections.append("Agent = capacites_phase8(Agent, fabrique_revelation=GrilleAvecMarquage)")
    sections.append(f"Agent = candidat_partage_phase9(Agent, segmentation={segmentation!r}, mode={mode!r}, "
                    f"memoire={memoire!r}, methode_roles={methode_roles!r}, camera={camera!r})")
    programme = "\n\n".join(sections) + "\n"
    compile(programme, "agent.py", "exec")
    return programme


def preparer_notebook(source, destination, identifiant, revision, *, segmentation="contraste", mode="robuste",
                      memoire=True, methode_roles="historique", camera="mediane"):
    meta = json.loads((source / "kernel-metadata.json").read_bytes())
    notebook = json.loads((source / meta["code_file"]).read_bytes())
    if meta["is_private"] is not True or meta["enable_internet"] is not False:
        raise ValueError("Le notebook doit rester privé et hors ligne.")
    if [c["id"] for c in notebook["cells"]] != ["gga-setup", "gga-modele", "gga-agent", "gga-serve"]:
        raise ValueError("Structure du notebook source inattendue.")
    meta.pop("id_no", None)
    nom = identifiant.split("/", 1)[1] + ".ipynb"
    meta.update(id=identifiant, title=f"GGA Phase 9 {revision[:7]}", code_file=nom)
    programme = assembler_phase9(segmentation=segmentation, mode=mode, memoire=memoire,
                                 methode_roles=methode_roles, camera=camera)
    notebook["cells"][2]["source"] = f"AGENT_CODE = {programme!r}\n"
    for cell in notebook["cells"]:
        cell["execution_count"] = None
        cell["outputs"] = []
        compile("".join(cell["source"]), cell["id"], "exec")
    if "write_text(AGENT_CODE" not in "".join(notebook["cells"][3]["source"]):
        raise ValueError("Le notebook ne transmet pas le programme assemblé au relais.")
    destination.mkdir(parents=True, exist_ok=True)
    empreintes = {"revision": revision, "agent_sha256": hashlib.sha256(programme.encode()).hexdigest(),
                  "modeles": meta["model_sources"], "options": {"segmentation": segmentation,
                  "mode": mode, "memoire": memoire, "roles": methode_roles, "camera": camera}}
    for fichier, objet in ((nom, notebook), ("kernel-metadata.json", meta)):
        octets = (json.dumps(objet, ensure_ascii=False, indent=2) + "\n").encode()
        (destination / fichier).write_bytes(octets)
        empreintes[fichier] = hashlib.sha256(octets).hexdigest()
    (destination / "empreintes.json").write_text(json.dumps(empreintes, indent=2) + "\n", encoding="utf8")
    return empreintes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    p.add_argument("--identifiant", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--segmentation", choices=("contraste", "historique"), default="contraste")
    p.add_argument("--mode", choices=("direct", "robuste"), default="robuste")
    p.add_argument("--sans-memoire", action="store_true")
    p.add_argument("--roles", choices=("probabiliste", "historique"), default="historique")
    p.add_argument("--camera", choices=("mediane", "flux", "aucune"), default="mediane")
    a = p.parse_args()
    print(json.dumps(preparer_notebook(a.source, a.destination, a.identifiant, a.revision,
                                      segmentation=a.segmentation, mode=a.mode, memoire=not a.sans_memoire,
                                      methode_roles=a.roles, camera=a.camera)))


if __name__ == "__main__":
    main()
