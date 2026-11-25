"""Intégration des contrôleurs temporels derrière un contrat visuel explicite."""

from __future__ import annotations

import re

from agent.candidat import AgentCandidat
from agent.perception_dynamique import levier_et_verticale, mobile_et_fanion
from agent.planification_multihorizon import ObjectifTemporel, PlanificateurMultiHorizon
from agent.protocole import Action, Observation
from agent.vision_locale import _miniature_rgb


def _contrat_temporel(info: dict):
    controles = str(info.get("controls", "")).lower()
    if re.search(r"\b(?:left|right) arrow\b|\barrow keys\b", controles):
        touches = ("ArrowLeft", "ArrowRight")
    elif re.search(r"\ba\s*(?:/|and|,)\s*d\b", controles):
        touches = ("a", "d")
    else:
        return None
    if re.search(r"\b(?:grid|turn.based|mouse|click|jump)\b", controles):
        return None
    description = str(info.get("description", "")).lower()
    if re.search(r"\b(?:keep|hold|balance|stabilize)\b", description) and re.search(
        r"\bred (?:lever|rod|arm)\b.*\b(?:upright|vertical)\b", description,
    ):
        return touches, True, levier_et_verticale
    if re.search(r"\b(?:reach|touch)\b.*\byellow flag\b", description) and re.search(
        r"\b(?:black|dark) (?:car|cart|vehicle)\b", description,
    ):
        return touches, False, mobile_et_fanion
    return None


class AgentPhase3(AgentCandidat):
    def __init__(self, coach=None, *, vision_reactive: bool = True, navigation_visuelle: bool = True):
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle)

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.planificateur = None
        self.contrat_temporel = None
        self.dernier_plan_s = None

    def _choisir_action(self, obs: Observation, outils_disponibles: set[str], doit_demarrer: bool) -> Action:
        repli = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
        if not (
            self.tour > 1 and not doit_demarrer and obs.program_left_s <= 0
            and {"press_key", "wait"} <= outils_disponibles
            and repli.meta.get("phase") in {"navigation", "attente", "repli"}
        ):
            return repli
        contrat = _contrat_temporel(obs.info)
        if contrat is None:
            return repli
        touches, cyclique, mesurer = contrat
        miniature = _miniature_rgb(obs.image, 320)
        mesure = mesurer(miniature) if miniature is not None else None
        if mesure is None:
            return repli
        if self.planificateur is None or contrat != self.contrat_temporel:
            objectif = ObjectifTemporel(.03, 10 if cyclique else 1)
            self.planificateur = PlanificateurMultiHorizon(0, cyclique, objectif, optimiseur="cem")
            self.contrat_temporel = contrat
        plan = self.planificateur
        if (
            self.dernier_plan_s is None or not .03 <= obs.elapsed_s - self.dernier_plan_s <= .50
            or obs.last_action.get("ok") is not True
        ):
            plan.observation_perdue()
        self.dernier_plan_s = obs.elapsed_s
        commande = plan.step(*mesure)
        meta = {"phase": "planification_temporelle", "partie": self.index_partie}
        if commande == 0:
            return Action("wait", {"duration_ms": 160}, meta)
        return Action("press_key", {"key": touches[int(commande > 0)], "hold_ms": 160}, meta)
