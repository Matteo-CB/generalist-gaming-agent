"""ACG-X 3.0. Sélection des actions dans les capacités déclarées, avec repli légal."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

from agent.candidat_phase4 import AgentPhase4, touches_interception
from agent.candidat_phase6 import AgentPhase6
from agent.combat_visuel import CombatVisuel
from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action
from agent.roles_scene import decrire_scene
from agent.vision_locale import cible_saillante


class AgentPhase7(AgentPhase6):
    def __init__(self, coach=None, *, combat="impulsion", semantique=True, vision_reactive=True, navigation_visuelle=True):
        self.mode_combat = combat
        self.activer_roles = semantique
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle)

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.combat = CombatVisuel(self.mode_combat)
        self.couverture_phase7 = Counter()
        self._profil_phase7, self._texte_phase7 = None, None
        self._demande_roles = None
        self._prochains_roles = 0.
        self._sequence_roles = {}

    def _roles(self, obs, texte, pistes, canal):
        if not self.activer_roles or self.executant is None or not hasattr(self.coach, "modele"):
            return None
        if self._demande_roles is not None:
            generation, origine, provenance, futur = self._demande_roles
            if not futur.done():
                return None
            self._demande_roles = None
            age = obs.elapsed_s - origine
            if generation == self.generation_vision and provenance == canal and 0 <= age <= 2.7:
                try:
                    roles = futur.result()
                except (OSError, RuntimeError, TypeError, ValueError):
                    roles = {}
                roles = {role: i for role, i in roles.items() if i in pistes and pistes[i].observations >= 3}
                if roles:
                    self.couverture_phase7["roles_valides"] += 1
                    self._sequence_roles = roles
                    return roles, round(1000 * age)
                self.couverture_phase7["roles_vides"] += 1
            else:
                self.couverture_phase7["roles_perimes"] += 1
        if (obs.elapsed_s < self._prochains_roles or len(pistes) < 2 or self.tour < 5
                or self.demande is not None and not self.demande[2].done()):
            return None
        selection = sorted(pistes.values(), key=lambda p: (-p.observations, -p.objet.taille))[:10]
        positions = [[p.identifiant, round(p.objet.x, 2), round(p.objet.y, 2), round(p.dx, 2), round(p.dy, 2)]
                     for p in selection]
        if self._sequence_roles:
            contexte = f"Last visible roles: {self._sequence_roles}."
        else:
            contexte = "Motion tracks from consecutive frames."
        if self.acgx.depuis_progres > 12:
            contexte += f"Recent stagnation {self.acgx.depuis_progres} decisions."
        fut = self.executant.submit(decrire_scene, self.coach, obs.image,
                                    str(obs.info.get("description", "")), texte, positions, contexte)
        self._demande_roles = self.generation_vision, obs.elapsed_s, canal, fut
        self._prochains_roles = obs.elapsed_s + 5.
        return None

    def _conseil(self, obs, outils, largeur, hauteur, *, appliquer):
        demande = self._demande_roles
        if demande is not None and not demande[3].done():
            return None
        return super()._conseil(obs, outils, largeur, hauteur, appliquer=appliquer)

    def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
        texte = str(obs.info.get("controls", ""))
        if texte != self._texte_phase7:
            self._texte_phase7, self._profil_phase7 = texte, capacites_publiques(texte)
        profil = self._profil_phase7
        continuer_droit = profil.fermees and "continue straight" in texte.casefold()
        grille = self.navigation is not None and ("one grid step" in texte.casefold() or "turn-based" in texte.casefold())
        batte = touches_interception(obs.info)
        programme = obs.program_left_s > 0
        pret = self.tour > 1 and not doit_demarrer and not programme
        # L'interception et la grille gardent leur expert. Un rôle de tir explicite
        # écarte les appuis dont le faux positif avait été observé en combat.
        if pret and not grille and not batte and profil.tir:
            action = self.combat.proposer(obs, profil, outils_disponibles)
            if profil.verifier(action, outils_disponibles):
                self.acgx.temps = None
                self.couverture_phase7["combat"] += 1
                conseil = self._roles(obs, texte, self.combat.suivi_combat.pistes, "combat")
                if conseil:
                    roles, age = conseil
                    self.combat.designer_adversaire(roles.get("O"), obs.elapsed_s)
                    action.meta["age_conseil_ms"] = age
                return action
        if pret and not grille and not batte:
            if self.activer_appuis and {"press_key", "wait"} <= outils_disponibles:
                action = self.appuis.jouer(obs, profil)
                if profil.verifier(action, outils_disponibles):
                    self.acgx.temps = None
                    self.couverture_phase7["appuis"] += 1
                    return action
            # Une dimension suffit. Le rôle de saut/attaque a son propre contrôleur ;
            # ne pas l'envoyer au modèle de translation si le brief l'assigne déjà.
            directions = tuple(c for c in profil.directions if c not in {profil.saut, profil.tir} and profil.permet(c))
            if self.causal and directions and {"press_key", "wait"} <= outils_disponibles and not profil.saut:
                action = self.acgx.choisir(obs, replace(profil, directions=directions))
                conseil = self._roles(obs, texte, self.acgx.suivi.pistes, "terrain")
                if conseil and (cible := conseil[0].get("O")) in self.acgx.scene.entites:
                    entite = self.acgx.scene.entites[cible]
                    self.acgx.indice = entite.x, entite.y
                    self.acgx.expiration_indice = obs.elapsed_s + 1.
                    if action is not None:
                        action.meta["age_conseil_ms"] = conseil[1]
                if profil.verifier(action, outils_disponibles):
                    self.couverture_phase7["causal"] += 1
                    return action
        self.acgx.temps = None
        if continuer_droit and not programme and not batte and len(profil.directions) == 2:
            # Entre deux micro-corrections, l'inertie assure une action utile.
            if self.tour % 2 == 0 and "wait" in outils_disponibles:
                return Action("wait", {"duration_ms": 160}, {"phase": "trajectoire_libre"})
            ordre = tuple(c for c in self._cycle if c in profil.directions and profil.permet(c))
            if ordre:
                correction = profil.action((ordre[((self.tour - 1) // 2) % len(ordre)],), outils_disponibles,
                                            phase="navigation_masquee", duree=200)
                if correction is not None:
                    return correction
        action = AgentPhase4._choisir_action(self, obs, outils_disponibles, doit_demarrer)
        clic_centre = pret and profil.souris_action and action.meta.get("phase") == "clic"
        if profil.verifier(action, outils_disponibles) and action.tool not in {"wait", "skip"} and not clic_centre:
            return action
        if programme and profil.verifier(action, outils_disponibles):
            return action
        if pret and profil.souris_action and {"click", "sequence"} & outils_disponibles:
            largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
            point = cible_saillante(obs.image, largeur, hauteur)
            if point:
                x, y = point
                if profil.souris_action == "maintien" and "sequence" in outils_disponibles:
                    return Action("sequence", {"steps": [{"buttons": ["left"], "x": x, "y": y, "duration_ms": 140}]},
                                  {"phase": "interaction_visuelle"})
                if "click" in outils_disponibles:
                    return Action("click", {"button": "left", "x": x, "y": y}, {"phase": "interaction_visuelle"})
        if profil.touches and not grille:
            # Reprendre une action fonctionnelle de l'axe ou du rôle annoncé.
            # Éviter de répéter immédiatement une touche de saut quand le jeu attend un relâchement.
            if profil.saut and pret:
                if self.tour % 3 == 2:
                    tentative = profil.action((profil.saut,), outils_disponibles, phase="impulsion_saut", duree=65)
                    if tentative is not None:
                        return tentative
                if profil.verifier(action, outils_disponibles):
                    return action
            options = [k for k in profil.directions if k != profil.saut and profil.permet(k)]
            if not options and profil.interaction:
                options = [profil.interaction]
            if options:
                tentative = profil.action((options[((self.tour - 1) // 3) % len(options)],), outils_disponibles,
                                          phase="navigation_masquee", duree=120)
                if tentative is not None:
                    return tentative
        if profil.verifier(action, outils_disponibles):
            return action
        return Action("wait", {"duration_ms": 100}, {"phase": "action_indisponible"}) if "wait" in outils_disponibles else Action("skip")
