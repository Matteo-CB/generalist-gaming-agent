"""Candidat monotone dérivé du champion, avec combat isolable."""
from __future__ import annotations

from collections import Counter
import re

from agent.candidat_phase6 import AgentPhase6
from agent.combat_visuel import CombatVisuel
from agent.commandes_phase7 import capacites_publiques
from agent.portefeuille_phase8 import OffreCompetence, PortefeuilleCombat
from agent.protocole import Action
from agent.vision_locale import _miniature_rgb


class AgentPhase8(AgentPhase6):
    def __init__(self, coach=None, *, strategie="adaptatif", dosage=True, trajectoire=True,
                 vision_reactive=True, navigation_visuelle=True):
        self.strategie_phase8 = strategie
        self.dosage_phase8, self.trajectoire_phase8 = dosage, trajectoire
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle)
        self.interrompre = dosage

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.interception.anticiper = self.dosage_phase8
        self.combat_phase8 = CombatVisuel("impulsion")
        self.portefeuille_combat = PortefeuilleCombat(self.strategie_phase8)
        self.couverture_phase8 = Counter()
        self._controle_phase8, self._brief_phase8 = None, None
        self._profil_combat_phase8 = None
        self._dernier_evenement_phase8 = -1

    def _profil_opposition(self, obs):
        texte = str(obs.info.get("controls", ""))
        brief = str(obs.info.get("description", ""))
        if (texte, brief) != (self._controle_phase8, self._brief_phase8):
            self._controle_phase8, self._brief_phase8 = texte, brief
            opposition = re.search(r"\b(?:boss|enemy|enemies|opponent|foe|hostile|adversaire|ennemi)\b", brief, re.I)
            conflit = re.search(r"\b(?:turn.based|paddle|grid step|menu)\b", texte + " " + brief, re.I)
            profil = capacites_publiques(texte) if opposition and not conflit else None
            self._profil_combat_phase8 = profil if profil and profil.tir and profil.permet(profil.tir) else None
        return self._profil_combat_phase8

    def _repli_phase8(self, obs, outils, doit_demarrer):
        if self.trajectoire_phase8 and "wait" in outils and not doit_demarrer and obs.program_left_s == 0:
            controles = str(obs.info.get("controls", ""))
            if re.search(r"\bwait\s*:\s*continue straight\b", controles, re.I):
                profil = capacites_publiques(controles)
                if profil.fermees and profil.directions == ("ArrowLeft", "ArrowRight") and not profil.tir:
                    return Action("wait", {"duration_ms": 160}, {"phase": "inertie_explicite"})
        action = super()._choisir_action(obs, outils, doit_demarrer)
        phase = action.meta.get("phase")
        if (not self.dosage_phase8 or action.tool != "press_key"
                or phase not in {"interception_reflexe", "interception_predictive", "interception_macro"}):
            return action
        ballon, raquette = self.interception.balle, self.interception.raquette
        if ballon is None or raquette is None:
            return action
        x = ballon.x
        vx, vy = self.interception.vitesse
        if vy > .07:
            impact = (raquette.y - ballon.y) / vy
            if 0 < impact <= 1.35:
                rebond = (x + vx * impact) % 2
                x = min(rebond, 2 - rebond)
        distance = max(0., abs(x - raquette.x) - .12 * raquette.largeur)
        duree = max(42, min(160, round(160 * distance / max(.03, self.interception.impulsion))))
        return Action(action.tool, {**action.params, "hold_ms": duree}, {**action.meta, "phase": "interception_dosee"})

    def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
        profil = self._profil_opposition(obs)
        if self.strategie_phase8 == "champion":
            return super()._choisir_action(obs, outils_disponibles, doit_demarrer)
        if profil is None or doit_demarrer or self.tour <= 1 or obs.program_left_s > 0:
            return self._repli_phase8(obs, outils_disponibles, doit_demarrer)
        acteur, portefeuille = self.combat_phase8, self.portefeuille_combat
        strategie = self.strategie_phase8
        contexte = "stable"
        if strategie in {"impulsion","fixe","visuel","adaptatif"}:
            expert = strategie
        else:
            image = _miniature_rgb(obs.image, 176)
            perdu, inflige = acteur.barres_combat.lire(image) if image is not None else (0., 0.)
            valide = obs.last_action.get("ok") is True and not obs.last_action.get("dropped") and not obs.last_action.get("replaced")
            portefeuille.credit(inflige, perdu, valide=valide)
            if perdu >= .015:
                self._dernier_evenement_phase8 = portefeuille.instant
            pression = portefeuille.instant - self._dernier_evenement_phase8 <= 5
            contexte = "pression" if pression else "stable"
            barre = acteur.barres_combat.barres
            observe = bool(barre and barre[1])
            offres = (
                OffreCompetence("impulsion", 1., .16, .78, .04, .12, 9, "perte_visible", "impulsion"),
                OffreCompetence("visuel", .85 if profil.directions else .1, .18 if pression else .11,
                                .56, .10, 3.3, 9, "perte_visible", "impulsion"),
                OffreCompetence("fixe", .95, .12, .63, .06, .12, 7, "perte_visible", "impulsion"),
            )
            expert = portefeuille.choisir(offres, contexte, terminer=perdu >= .16) if observe else "impulsion"
        acteur.mode = expert
        action = acteur.proposer(obs, profil, outils_disponibles)
        if profil.verifier(action, outils_disponibles):
            self.acgx.temps = None
            self.couverture_phase8[expert] += 1
            portefeuille.enregistrer_acte(contexte, expert)
            action.meta["expert_combat"] = expert
            return action
        return self._repli_phase8(obs, outils_disponibles, doit_demarrer)
