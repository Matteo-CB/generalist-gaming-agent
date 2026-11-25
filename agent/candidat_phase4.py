"""Acteur visuel à interception prédictive et reprise des macros obsolètes."""

from __future__ import annotations

import re
from collections import Counter

from agent.candidat_phase3 import AgentPhase3
from agent.interception_visuelle import SuiviInterception
from agent.protocole import Action, Observation
from agent.vision_locale import _miniature_rgb


def touches_interception(info):
    brief = str(info.get("description", "")).lower()
    controles = str(info.get("controls", "")).lower()
    if not re.search(r"\b(?:paddle|bat)\b", brief + " " + controles) or not re.search(r"\bball\b", brief):
        return None
    if re.search(r"\barrow keys\b|\b(?:left|right) arrow\b", controles):
        return "ArrowLeft", "ArrowRight"
    if re.search(r"\ba\s*(?:/|and|,)\s*d\b", controles):
        return "a", "d"
    return None


class AgentPhase4(AgentPhase3):
    def __init__(
        self, coach=None, *, vision_reactive=True, navigation_visuelle=True, anticiper=False,
        apprendre=True, interrompre=False,
    ):
        self.anticiper = anticiper
        self.apprendre = apprendre
        self.interrompre = interrompre
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle)

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.interception = SuiviInterception(anticiper=self.anticiper, apprendre=self.apprendre)
        self.derniere_direction = 0
        self.diagnostics_interception = Counter()

    def _choisir_action(self, obs: Observation, outils_disponibles: set[str], doit_demarrer: bool) -> Action:
        precedente = self.derniere_direction
        self.derniere_direction = 0
        touches = touches_interception(obs.info)
        if (
            self.tour > 1 and not doit_demarrer and touches
            and {"press_key", "wait"} <= outils_disponibles
        ):
            image = _miniature_rgb(obs.image, 176)
            derniere = obs.last_action
            if not derniere.get("ok") or derniere.get("dropped") or derniere.get("replaced"):
                precedente = 0
            decision = self.interception.observer(image, obs.elapsed_s, precedente) if image is not None else None
            if decision is None:
                self.diagnostics_interception["objets_indisponibles"] += 1
            elif self.interception.vues_mobiles >= 1:
                touche = touches[int(decision.direction > 0)]
                macro_obsolete = (
                    self.interrompre and decision.impact_s is not None and decision.impact_s <= .55
                    and decision.direction != 0 and touches[int(decision.direction < 0)] in obs.held.get("keys", ())
                    and decision.erreur >= self.interception.raquette.largeur / 2
                )
                if not (obs.program_left_s > 0 and "skip" in outils_disponibles) or macro_obsolete:
                    phase = "interception_macro" if macro_obsolete else (
                        "interception_predictive" if decision.impact_s is not None else "interception_reflexe"
                    )
                    self.diagnostics_interception[phase] += 1
                    self.derniere_direction = decision.direction
                    if decision.direction:
                        return Action("press_key", {"key": touche, "hold_ms": 160}, {"phase": phase})
                    return Action("wait", {"duration_ms": 160}, {"phase": phase})
        return super()._choisir_action(obs, outils_disponibles, doit_demarrer)
