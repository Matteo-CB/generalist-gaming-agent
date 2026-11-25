"""Resolution des donnees locales hors depot et normalisation officielle."""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES_DEFAUT = RACINE.parent / "00_Donnees_Competition_Kaggle"
DIRECTIONS = ("maximize", "minimize")


def resoudre_donnees(chemin: Path | str | None = None) -> Path:
    """Localise le dossier local contenant games.json et gga/protocol.py."""
    candidats: list[Path] = []
    if chemin is not None:
        candidats.append(Path(chemin))
    env_root = os.environ.get("GGA_ROOT")
    if env_root:
        candidats.append(Path(env_root))
    candidats.append(DOSSIER_DONNEES_DEFAUT)

    for candidat in candidats:
        if (candidat / "games.json").is_file() and (candidat / "gga" / "protocol.py").is_file():
            chemin_str = str(candidat.resolve())
            if chemin_str in sys.path:
                sys.path.remove(chemin_str)
            sys.path.insert(0, chemin_str)
            return candidat.resolve()

    raise FileNotFoundError(
        "Dossier officiel introuvable (attendu: games.json et gga/protocol.py "
        f"dans {DOSSIER_DONNEES_DEFAUT} ou GGA_ROOT)."
    )


def charger_registre_jeux(chemin: Path | str | None = None) -> dict[str, Any]:
    """Charge games.json depuis le dossier local des donnees de competition."""
    dossier = resoudre_donnees(chemin)
    return json.loads((dossier / "games.json").read_text(encoding="utf-8"))


def plancher_effectif(regles_score: dict[str, Any] | None) -> float | None:
    """Calcule le plancher officiel max(floor, idle) pour un jeu."""
    if not regles_score:
        return None
    valeurs = [
        float(regles_score[cle])
        for cle in ("floor", "idle")
        if regles_score.get(cle) is not None
    ]
    return max(valeurs) if valeurs else None


def normaliser_score(
    valeur: float,
    reference: float,
    direction: str = "maximize",
    plancher: float | None = None,
) -> float:
    """Applique la regle exacte gga.scoring.normalize bornee sur [0, 1]."""
    if not (math.isfinite(valeur) and math.isfinite(reference)):
        raise ValueError("Les metriques doivent etre finies")
    if direction not in DIRECTIONS:
        raise ValueError(f"Direction invalide: {direction!r}")
    if direction == "minimize":
        fraction = (reference / valeur) if valeur > 0 else 0.0
    else:
        base = 0.0 if plancher is None else float(plancher)
        if reference <= base:
            raise ValueError("La reference doit depasser le plancher")
        fraction = (valeur - base) / (reference - base)
    return min(1.0, max(0.0, float(fraction)))


def moyenne_classement(scores_par_jeu: dict[str, float]) -> float:
    """Moyenne non ponderee des scores normalises sur l'ensemble des jeux."""
    if not scores_par_jeu:
        return 0.0
    return float(statistics.fmean(scores_par_jeu.values()))
