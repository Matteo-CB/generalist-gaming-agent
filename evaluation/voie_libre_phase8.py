"""Apply the isolated clear-path intervention to the unmodified champion class."""
from __future__ import annotations

import re

from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action


def trajectoire_libre(champion):
    class VoieLibre(champion):
        def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
            if "wait" in outils_disponibles and not doit_demarrer and obs.program_left_s == 0:
                texte = str(obs.info.get("controls", ""))
                if re.search(r"\bwait\s*:\s*continue straight\b", texte, re.I):
                    c = capacites_publiques(texte)
                    if c.fermees and c.directions == ("ArrowLeft","ArrowRight") and not c.tir:
                        return Action("wait", {"duration_ms":160}, {"phase":"inertie_explicite"})
            return super()._choisir_action(obs, outils_disponibles, doit_demarrer)
    return VoieLibre
