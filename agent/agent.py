"""Agent de base v0 conforme au contrat API 1.3."""

from __future__ import annotations

import time
from typing import Any

from agent.protocole import (
    API_VERSION,
    OUTILS_VALIDES,
    Action,
    Observation,
    ToolSpec,
    securiser_action,
)

VERSION_AGENT = "v0"


class Agent:
    """Baseline deterministe multi-jeux respectant le contrat API 1.3."""

    def __init__(self) -> None:
        self.dernier_temps = float("inf")
        self.tour = 0
        self.index_partie = 0
        self.dernier_outil = "aucun"
        self.derniere_latence_ms = 0.0
        self._cycle = ("ArrowRight", "ArrowUp", "ArrowLeft", "ArrowDown")

    def reinitialiser_partie(self, obs: Observation) -> None:
        """Reinitialise l'etat interne lorsqu'un nouveau jeu demarre."""
        self.index_partie += 1
        self.tour = 0
        self.dernier_outil = "aucun"

    def est_nouvelle_partie(self, obs: Observation) -> bool:
        """Detecte le passage a un nouveau jeu selon le contrat API 1.3."""
        if obs.elapsed_s < self.dernier_temps:
            return True
        if obs.elapsed_s == self.dernier_temps and not obs.last_action and self.tour > 0:
            return True
        return False

    def _chute_ou_relance(self, obs: Observation) -> bool:
        chutes = obs.last_action.get("dropped") if isinstance(obs.last_action, dict) else None
        if not isinstance(chutes, list):
            return False
        return any(
            isinstance(item, dict) and item.get("code") in ("reload", "relaunch")
            for item in chutes
        )

    def _choisir_action(
        self,
        obs: Observation,
        outils_disponibles: set[str],
        doit_demarrer: bool,
    ) -> Action:
        info = obs.info if isinstance(obs.info, dict) else {}
        largeur = int(info.get("width", 1600))
        hauteur = int(info.get("height", 1000))
        controles = str(info.get("controls", "")).lower()
        meta_base = {
            "version": VERSION_AGENT,
            "api": API_VERSION,
            "partie": self.index_partie,
            "tour": self.tour,
        }

        if self.tour == 1 or doit_demarrer:
            if ("press space" in controles or "space to start" in controles) and "press_key" in outils_disponibles:
                return Action("press_key", {"key": "Space", "hold_ms": 120}, {**meta_base, "phase": "demarrage_espace"})
            if "press any key" in controles and "press_key" in outils_disponibles:
                return Action("press_key", {"key": "ArrowRight", "hold_ms": 120}, {**meta_base, "phase": "demarrage_touche"})
            if ("click play" in controles or "click ok" in controles or "click" in controles) and "click" in outils_disponibles:
                return Action(
                    "click",
                    {"x": largeur // 2, "y": hauteur // 2, "button": "left"},
                    {**meta_base, "phase": "demarrage_clic"},
                )

        if ("arrow" in controles or "wasd" in controles) and "press_key" in outils_disponibles:
            touche = self._cycle[(self.tour - 1) % len(self._cycle)]
            return Action("press_key", {"key": touche, "hold_ms": 200}, {**meta_base, "phase": "navigation"})

        if "click" in controles and "click" in outils_disponibles:
            x_cible = largeur // 2
            y_cible = hauteur // 2
            return Action("click", {"x": x_cible, "y": y_cible, "button": "left"}, {**meta_base, "phase": "clic"})

        if "wait" in outils_disponibles:
            return Action("wait", {"duration_ms": 200}, {**meta_base, "phase": "attente"})

        return Action("skip", {}, {**meta_base, "phase": "repli"})

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        debut = time.perf_counter()
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.dernier_temps = float(obs.elapsed_s)
        self.tour += 1

        outils_disponibles = {t.name for t in tools} if tools else set(OUTILS_VALIDES)
        info = obs.info if isinstance(obs.info, dict) else {}
        largeur = int(info.get("width", 1600))
        hauteur = int(info.get("height", 1000))
        doit_demarrer = self._chute_ou_relance(obs)

        action_brute = self._choisir_action(obs, outils_disponibles, doit_demarrer)
        action = securiser_action(action_brute, largeur=largeur, hauteur=hauteur)
        self.dernier_outil = action.tool
        self.derniere_latence_ms = (time.perf_counter() - debut) * 1000.0
        return action
