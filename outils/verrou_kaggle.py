"""Décision de blocage avant toute soumission officielle de l'équipe."""

from __future__ import annotations

import math
from dataclasses import dataclass


TERMINAUX = {"COMPLETE", "ERROR", "FAILED", "CANCELLED", "CANCELED"}


@dataclass(frozen=True)
class SoumissionEquipe:
    reference: int
    date_utc: str
    statut: str
    score_public: float | None

    @property
    def etat(self):
        return self.statut.removeprefix("SubmissionStatus.").upper()


@dataclass(frozen=True)
class CandidatKaggle:
    revision: str
    ordre: int
    qualifie: bool
    sans_regression: bool
    score_comparable: float | None


def choisir_candidat_kaggle(candidats):
    """Choisit une seule version après la levée du verrou et les contrôles d'équipe."""
    if not candidats:
        return None
    recent = max(candidats, key=lambda c: c.ordre)
    if recent.qualifie and recent.sans_regression:
        return recent
    eligibles = [c for c in candidats if c.qualifie and c.sans_regression and c.score_comparable is not None
                 and math.isfinite(c.score_comparable)]
    return max(eligibles, key=lambda c: (c.score_comparable, c.ordre), default=None)


def blocage_kaggle(
    soumissions: tuple[SoumissionEquipe, ...], *, equipe_verifiee: bool, verrou_pris: bool,
    derniere_analysee: int | None, autorisation_apres_echec: int | None = None,
) -> str | None:
    """Une réponse vide autorise la suite des vérifications, dont le quota."""
    if not equipe_verifiee:
        return "Statuts de toute l'équipe non confirmés."
    if any(s.etat not in TERMINAUX for s in soumissions):
        return "Soumission active ou statut incertain."
    if not verrou_pris:
        return "Verrou partagé absent ou appartenant à un autre membre."
    if not soumissions:
        return None
    derniere = max(soumissions, key=lambda s: (s.date_utc, s.reference))
    if derniere_analysee != derniere.reference:
        return "Dernier résultat à archiver et analyser."
    echec = derniere.etat != "COMPLETE" or derniere.score_public is None or not math.isfinite(derniere.score_public)
    if echec and autorisation_apres_echec != derniere.reference:
        return "Autorisation explicite requise après une évaluation sans score."
    return None
