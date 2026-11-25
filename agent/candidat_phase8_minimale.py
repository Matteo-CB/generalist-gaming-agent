"""Interventions minimales appliquées à une classe Phase 6 inchangée."""
from __future__ import annotations

import re

from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action


def phase8_minimale(champion, *, trajectoire=True, masque=True):
    class CandidatMinimal(champion):
        def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
            choisir = super()._choisir_action
            if obs.program_left_s > 0 or not (trajectoire or masque):
                return choisir(obs, outils_disponibles, doit_demarrer)
            texte = str(obs.info.get("controls", ""))
            if not re.search(r"\bonly legal actions\b|\bliste exhaustive\b", texte, re.I):
                return choisir(obs, outils_disponibles, doit_demarrer)
            profil = capacites_publiques(texte)
            if not profil.fermees:
                return choisir(obs, outils_disponibles, doit_demarrer)
            if (trajectoire and "wait" in outils_disponibles and not doit_demarrer
                    and re.search(r"\bwait\s*:\s*continue straight\b", texte, re.I)
                    and profil.directions == ("ArrowLeft", "ArrowRight") and not profil.tir):
                return Action("wait", {"duration_ms": 160}, {"phase": "inertie_explicite"})
            if not masque:
                return choisir(obs, outils_disponibles, doit_demarrer)
            cycle = self._cycle
            legales = tuple(c for c in cycle if profil.permet(c))
            if len(legales) == len(cycle):
                return choisir(obs, outils_disponibles, doit_demarrer)
            if not legales:
                legales = tuple(c for c in (profil.saut, profil.interaction, profil.tir)
                                if c is not None and profil.permet(c))
            if legales:
                try:
                    self._cycle = legales
                    action = choisir(obs, outils_disponibles, doit_demarrer)
                finally:
                    self._cycle = cycle
            else:
                action = choisir(obs, outils_disponibles, doit_demarrer)
            if profil.verifier(action, outils_disponibles):
                return action
            if "wait" in outils_disponibles:
                return Action("wait", {"duration_ms": 100}, {"phase": "masque_repli"})
            return Action("skip", {}, {"phase": "masque_repli"})
    return CandidatMinimal
