"""Synchronise le code de la revision validee vers le miroir prive."""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from harnais_local.chargeur import RACINE

RACINES = {
    "agent",
    "harnais_local",
    "entrainement",
    "evaluation",
    "notebooks",
    "outils",
    "tests",
}
FICHIERS = {".gitignore", ".gitattributes", "requirements.txt", "requirements-recherche.txt"}
MOTS_INTERDITS = ("assets", "kit", "gga", "kaggle_evaluation")


def autorise(nom: str) -> bool:
    """Controle strict du perimetre autorise pour le miroir Drive 05."""
    chemin = PurePosixPath(nom)
    if chemin.is_absolute() or ".." in chemin.parts:
        return False
    if any(p in MOTS_INTERDITS for p in chemin.parts):
        return False
    if len(chemin.parts) == 1:
        return nom in FICHIERS
    return chemin.parts[0] in RACINES and chemin.suffix in (".py", ".json")


def synchroniser(destination: Path, revision: str = "HEAD") -> list[str]:
    """Extrait git archive <revision> dans destination en renommant les dotfiles."""
    if not destination.is_dir():
        raise ValueError("Le dossier Drive de destination doit exister au prealable.")
    archive = subprocess.check_output(["git", "archive", revision], cwd=RACINE)
    touches: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        elements = [e for e in tar if e.isfile()]
        refus = [e.name for e in elements if not autorise(e.name)]
        if refus:
            raise ValueError(f"Fichiers hors du perimetre du miroir : {refus}.")
        for element in elements:
            nom = "dot" + element.name if element.name.startswith(".") else element.name
            cible = destination / nom
            flux = tar.extractfile(element)
            if flux is None:
                continue
            contenu = flux.read()
            if cible.exists() and cible.read_bytes() == contenu:
                continue
            cible.parent.mkdir(parents=True, exist_ok=True)
            temporaire = cible.with_name(cible.name + ".tmp")
            with temporaire.open("xb") as fichier:
                fichier.write(contenu)
            temporaire.replace(cible)
            touches.append(nom)
    return touches


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    touches = synchroniser(args.destination, args.revision)
    print(f"{len(touches)} fichiers synchronises.")


if __name__ == "__main__":
    principal()
