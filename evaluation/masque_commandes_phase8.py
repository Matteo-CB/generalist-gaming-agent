"""Conservative exhaustive-control mask ablation on the exact champion."""
from __future__ import annotations

import re

from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action


def commandes_masquees(champion):
    class AvecMasque(champion):
        def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
            texte = str(obs.info.get("controls", ""))
            if not re.search(r"\bonly legal actions\b|\bliste exhaustive\b", texte, re.I):
                return super()._choisir_action(obs, outils_disponibles, doit_demarrer)
            profil = capacites_publiques(texte)
            cycle = self._cycle
            legales = [c for c in cycle if profil.permet(c)]
            if not profil.fermees or set(cycle) == set(legales) or obs.program_left_s > 0:
                return super()._choisir_action(obs, outils_disponibles, doit_demarrer)
            if not legales:
                legales = [c for c in (profil.saut, profil.interaction, profil.tir)
                           if c is not None and profil.permet(c)]
            try:
                self._cycle = legales or cycle
                action = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
            finally:
                self._cycle = cycle
            if profil.verifier(action, outils_disponibles):
                return action
            return Action("wait", {"duration_ms":100}, {"phase":"masque_repli"})
    return AvecMasque
