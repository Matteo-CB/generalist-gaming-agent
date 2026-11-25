"""ACG-X 2.0. Rôles visuels, identification locale et compétences déclaratives."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from agent.appuis_visuels import AppuisVisuels
from agent.banque_adaptative import BanqueAdaptative
from agent.candidat_phase4 import AgentPhase4
from agent.candidat_phase5 import ActeurCausal, AgentPhase5
from agent.commandes import VECTEURS, lire_commandes
from agent.competence_terrain import competence_mathematique, executer_terrain, proposer_terrain
from agent.planification_terrain import planifier_terrain
from agent.scene_causale import SceneCausale, indice_teinte


class ActeurTerrain(ActeurCausal):
    def __init__(self, *, mode="impulsion", rupture=True, semantique=True, actif=False):
        super().__init__()
        self.scene = SceneCausale()
        self.banque = BanqueAdaptative(rupture=rupture)
        self.mode, self.semantique, self.actif = mode, semantique, actif
        self.teinte = None
        self.indice = None
        self.expiration_indice = -1.
        self.compte_sondes = Counter()
        self.couverture = Counter()
        self.rng_terrain = np.random.default_rng(811)
        self.competence = competence_mathematique()
        self.compiled_neural = None
        self.mode_competence = "mathematique"
        self.depuis_progres = 0
        self.derniere_distance = None
        self.roles = {}
        self.contextes = deque(maxlen=20)
        self.compiled_a = None

    def sonder(self, commandes):
        if not self.actif:
            return super().sonder(commandes)
        historique = self.banque.commandes
        # Varie les impulsions pour séparer les retards et rééquilibre la couverture.
        def cout(c):
            repetition = .75 * sum(k == VECTEURS.get(c, (0, 0)) for k in historique)
            return self.compte_sondes[c] + repetition + self.alea.random() * .65
        choix = min(commandes, key=cout)
        self.compte_sondes[choix] += 1
        return choix

    def reconnaitre_cible(self, image):
        self.scene.observer(image, self.suivi)
        identifiant = self.modele_actif[0] if self.modele_actif is not None else None
        cible = self.scene.designer(self.suivi, self.teinte if self.semantique else None, identifiant, self.indice)
        self.couverture[self.scene.mode] += 1
        return cible

    def choisir(self, obs, profil):
        if self.semantique:
            self.teinte = indice_teinte(str(obs.info.get("description", "")))
        self.roles = {"sauter": profil.saut, "interagir": profil.interaction, "tirer": profil.tir}
        if obs.elapsed_s > self.expiration_indice:
            self.indice = None
        action = super().choisir(obs, profil)
        self.banque.actif = (self.modele_actif[0], self.dernier_modele) if self.modele_actif and self.dernier_modele else None
        if self.compiled_a is not None and (
            self.compiled_a != self.modele_actif or (self.depuis_progres > 16 and self.distance is not None and self.distance > .085)
        ):
            self.compiled_neural = self.compiled_a = None
            self.contextes.clear()
            self.couverture["repli_neuronal"] += 1
        return action

    def evaluer_proposition(self, programme, signature):
        if signature != self.modele_actif or len(self.contextes) < 6:
            return False
        ecarts = []
        for variables, options in self.contextes:
            def cout(c):
                choix = executer_terrain(c, variables, options, lambda: "sonder")
                if choix == "attendre":
                    return options[0][1]
                return options[int(choix)][1] if choix.isdecimal() else max(o[1] for o in options) + .025
            ecarts.append(cout(programme) - cout(self.competence))
        if max(ecarts) <= .014 and float(np.mean(ecarts)) < -.001:
            self.compiled_neural = programme
            self.compiled_a = signature
            self.neuronaux_acceptes += 1
            return True
        return False

    def choisir_cle(self, phase, commandes, modele, erreur, vitesse, precedentes):
        if phase == "repos":
            return None
        calcul_shadow = self.mode_competence != "mathematique" and self.banque.instant % 4 == 0
        impulsion = self.mode == "impulsion" and self.compiled_neural is None
        if impulsion and not calcul_shadow:
            return super().choisir_cle(phase, commandes, modele, erreur, vitesse, precedentes)
        i = self.modele_actif[0]
        autres = [m for m in self.banque.candidats.get(i, ()) if m is not modele and m.qualite() is not None]
        autres = sorted((m for m in autres if m.qualite()[0] > .001 and m.qualite()[1] < .035),
                        key=lambda m: m.qualite()[0], reverse=True)
        vecteurs = [VECTEURS.get(c, (0, 0)) for c in commandes]
        mode = self.mode if self.mode != "impulsion" else "multi"
        couts = planifier_terrain(mode, (modele, *autres[:2]), vecteurs, erreur, vitesse, precedentes, self.rng_terrain)
        distance = float(np.linalg.norm(erreur))
        if self.derniere_distance is not None and distance < self.derniere_distance - .009:
            self.depuis_progres = 0
        else:
            self.depuis_progres += 1
        self.derniere_distance = distance
        variables = {"distance": distance, "vitesse": float(np.linalg.norm(vitesse)),
                     "incertitude": self.dernier_doute, "stagnation": min(1., self.depuis_progres / 20),
                     "temps": min(1., self.banque.instant / 200)}
        options = [(str(j), float(c), min(1., np.linalg.norm(v)), 1. / (1 + self.compte_sondes[k]))
                   for j, (c, v, k) in enumerate(zip(couts, vecteurs, commandes))]
        if self.banque.instant % 4 == 0:
            self.contextes.append((variables, options))
        if impulsion:
            return super().choisir_cle(phase, commandes, modele, erreur, vitesse, precedentes)
        competence = self.compiled_neural if self.compiled_neural is not None else self.competence
        cle = executer_terrain(competence, variables, options, lambda: "sonder")
        if cle == "sonder":
            return self.sonder(commandes)
        return commandes[int(cle)] if cle.isdecimal() else self.roles.get(cle)


class AgentPhase6(AgentPhase5):
    def __init__(self, coach=None, *, vision_reactive=True, navigation_visuelle=True, causal=True, mode="impulsion",
                 rupture=True, semantique=True, actif=False, appuis=True):
        self.options_terrain = {"mode": mode, "rupture": rupture, "semantique": semantique, "actif": actif}
        self.activer_appuis = appuis
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle, causal=causal)

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.acgx = ActeurTerrain(**self.options_terrain)
        if self.coach is not None and hasattr(self.coach, "modele"):
            self.acgx.mode_competence = "hybride"
        self.appuis = AppuisVisuels()
        self.prochaine_terrain = 0.
        self.demande_terrain = None

    def _synthetiser_terrain(self, obs, brief, texte):
        if self.executant is None or not hasattr(self.coach, "modele"):
            return
        a = self.acgx
        if self.demande_terrain is not None:
            generation, date, signature, futur = self.demande_terrain
            if not futur.done():
                return
            self.demande_terrain = None
            if generation == self.generation_vision and 0 <= obs.elapsed_s - date <= 5.8:
                try:
                    i, competence = futur.result()
                    if i in a.scene.entites and i != (a.modele_actif or (None,))[0]:
                        e = a.scene.entites[i]
                        if e.confiance >= .8:
                            a.indice = e.x, e.y
                            a.expiration_indice = obs.elapsed_s + 2.
                    a.evaluer_proposition(competence, signature)
                except (OSError, RuntimeError, ValueError, TypeError):
                    a.couverture["proposition_invalide"] += 1
        if self.demande is not None and not self.demande[2].done():
            return
        if obs.elapsed_s < self.prochaine_terrain or len(a.scene.entites) < 2 or self.tour < 8:
            return
        contexte = {"objets": [[e.id, round(e.x, 2), round(e.y, 2), round(e.dx, 3), round(e.dy, 3)]
                               for e in sorted(a.scene.entites.values(), key=lambda e: -e.aire)[:10]],
                    "cible": a.scene.cible, "controle": a.modele_actif, "erreur": round(a.dernier_doute, 4),
                    "ruptures": len(a.banque.alertes), "stagnation": a.depuis_progres}
        if a.dernier_modele is not None:
            contexte["effets"] = a.dernier_modele.poids[1:3].round(3).tolist()
        futur = self.executant.submit(proposer_terrain, self.coach, obs.image, brief, texte, contexte)
        self.demande_terrain = self.generation_vision, obs.elapsed_s, a.modele_actif, futur
        self.prochaine_terrain = obs.elapsed_s + 9.

    def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
        texte = str(obs.info.get("controls", ""))
        if texte != self.texte_commandes:
            self.profil = lire_commandes(texte)
            self.texte_commandes = texte
        profil = self.profil
        grille = self.navigation is not None and (
            "one grid step" in texte.casefold() or "turn-based" in texte.casefold()
        )
        if self.tour > 1 and not doit_demarrer and obs.program_left_s <= 0 and {"press_key", "wait"} <= outils_disponibles:
            if self.activer_appuis and (action := self.appuis.jouer(obs, profil)) is not None:
                self.acgx.temps = None
                return profil.filtrer(action, outils_disponibles)
            if self.causal and not grille and len(profil.directions) >= 3:
                action = self.acgx.choisir(obs, profil)
                brief = str(obs.info.get("description", ""))
                self._synthetiser_terrain(obs, brief, texte)
                if action is not None:
                    return profil.filtrer(action, outils_disponibles)
        self.acgx.temps = None
        action = AgentPhase4._choisir_action(self, obs, outils_disponibles, doit_demarrer)
        return profil.filtrer(action, outils_disponibles)
