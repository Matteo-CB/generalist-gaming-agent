"""Candidat ACG-X à perception temporelle et identification causale."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import replace
from random import Random

import numpy as np

from agent.candidat_phase4 import AgentPhase4
from agent.commandes import VECTEURS, lire_commandes
from agent.controleurs_acgx import cout_commande, executer_acgx, proposer_par_gemma, synthetiser_acgx
from agent.dynamiques_causales import BanqueCausale
from agent.protocole import Action, Observation
from agent.suivi_causal import SuiviCausal, occupation
from agent.vision_locale import _miniature_rgb


class ActeurCausal:
    def __init__(self, *, predictif=True, compenser=True, retard=True, inertie=True):
        self.suivi = SuiviCausal(compenser=compenser)
        self.banque = BanqueCausale(retard=retard, inertie=inertie)
        self.predictif = predictif
        self.proposition = None
        self.derniere = (0, 0)
        self.temps = None
        self.decouverte = None
        self.repairs = 0
        self.probes = 0
        self.alea = Random(1559)
        self.modele_actif = None
        self.distance = None
        self.lacunes = 0
        self.relecture = deque(maxlen=16)
        self.dernier_modele = None
        self.dernier_doute = 0.
        self.neuronaux_acceptes = 0

    @staticmethod
    def choisir_cle(phase, commandes, modele, erreur, vitesse, precedentes):
        if phase == "repos":
            return None
        if phase == "poursuivre":
            return min(commandes, key=lambda c: np.linalg.norm(
                erreur - modele.predire(vitesse, VECTEURS.get(c, (0, 0))),
            ))
        return min(commandes, key=lambda c: cout_commande(
            modele, erreur, vitesse, VECTEURS.get(c, (0, 0)), precedentes,
            3 + modele.retard if modele.inertiel else 1 + modele.retard,
        ))

    def examiner(self, arbre, statut):
        modele = self.dernier_modele
        if statut != self.modele_actif or self.proposition is None or len(self.relecture) < 8:
            return
        ecarts = []
        for conditions, commandes, erreur, vitesse, precedentes in self.relecture:
            def noter(programme):
                phase = executer_acgx(programme, conditions)
                if phase == "sonder":
                    return .10 if conditions["incertain"] else .24
                cle = self.choisir_cle(phase, commandes, modele, erreur, vitesse, precedentes)
                return cout_commande(modele, erreur, vitesse, VECTEURS.get(cle, (0, 0)),
                                     precedentes, 3 + modele.retard)

            ecarts.append(noter(arbre) - noter(self.proposition.arbre))
        if max(ecarts) <= .012 and float(np.mean(ecarts)) < -.0015:
            self.proposition = replace(self.proposition, arbre=arbre)
            self.neuronaux_acceptes += 1

    def reconnaitre_cible(self, image):
        candidats = [
            p for p in self.suivi.pistes.values()
            if p.observations >= 2 and .03 <= p.objet.largeur <= .21
            and .55 <= p.objet.largeur * image.shape[1] / (p.objet.hauteur * image.shape[0]) <= 1.65
            and .12 < occupation(p, image.shape[:2]) < .48
            and np.linalg.norm(self.suivi.deltas(p)) <= .025
        ]
        return max(candidats, key=lambda p: p.objet.taille) if candidats else None

    def sonder(self, commandes):
        return self.alea.choice(commandes)

    def choisir(self, obs, profil):
        image = _miniature_rgb(obs.image, 176)
        if image is None:
            self.temps = None
            return None
        contigu = (
            self.temps is not None and .02 <= obs.elapsed_s - self.temps <= .45
            and obs.last_action.get("ok") is True
            and not obs.last_action.get("dropped") and not obs.last_action.get("replaced")
        )
        self.temps = obs.elapsed_s
        self.suivi.observer(image)
        self.banque.ajouter(self.suivi, self.derniere, contigu=contigu)
        cible = self.reconnaitre_cible(image)
        controle_visible = self.modele_actif is None or self.modele_actif[0] in self.suivi.pistes
        if (cible is None or not controle_visible) and self.distance is not None and self.distance <= .10:
            self.lacunes += 1
            if self.lacunes <= 3:
                self.derniere = (0, 0)
                return Action("wait", {"duration_ms": 160}, {"phase": "acgx_verifier_occlusion"})
        else:
            self.lacunes = 0
        if cible is None:
            return None
        commandes = (None, *profil.directions)
        influence = self.banque.identifier(cible.identifiant)
        if influence is None:
            self.probes += 1
            cle = self.sonder(commandes)
            phase = "acgx_sonde"
        else:
            _, i, modele, incertitude = influence
            statut = i, modele.inertiel, modele.retard
            if statut != self.modele_actif:
                self.repairs += self.proposition is not None
                self.proposition = synthetiser_acgx(i, modele, predictif=self.predictif)
                self.modele_actif = statut
                self.relecture.clear()
            if self.decouverte is None:
                self.decouverte = self.banque.instant
            controle = self.suivi.pistes[i]
            erreur = np.asarray((cible.objet.x - controle.objet.x, cible.objet.y - controle.objet.y))
            vitesse = self.banque.vitesses[i]
            self.distance = float(np.linalg.norm(erreur))
            conditions = {"incertain": incertitude > .02, "proche": self.distance < max(.027, .53 * cible.objet.largeur),
                          "vitesse": np.linalg.norm(vitesse) > .016}
            self.dernier_modele, self.dernier_doute = modele, incertitude
            precedentes = tuple(self.banque.commandes)
            if self.banque.instant % 4 == 0:
                self.relecture.append((conditions, commandes, erreur, vitesse, precedentes))
            phase = executer_acgx(self.proposition.arbre, conditions)
            if phase == "sonder":
                self.probes += 1
                cle = self.sonder(commandes)
            else:
                cle = self.choisir_cle(phase, commandes, modele, erreur, vitesse, precedentes)
            phase = "acgx_" + phase
        self.derniere = VECTEURS.get(cle, (0, 0))
        if cle is None:
            return Action("wait", {"duration_ms": 160}, {"phase": phase})
        return Action("press_key", {"key": cle, "hold_ms": 160}, {"phase": phase})


class AgentPhase5(AgentPhase4):
    def __init__(
        self, coach=None, *, vision_reactive=True, navigation_visuelle=True, causal=True,
        predictif=True, compenser=True, retard=True, inertie=True,
    ):
        self.causal = causal
        self.options_causales = {"predictif": predictif, "compenser": compenser, "retard": retard, "inertie": inertie}
        super().__init__(coach, vision_reactive=vision_reactive, navigation_visuelle=navigation_visuelle)

    def reinitialiser_vision(self):
        super().reinitialiser_vision()
        self.acgx = ActeurCausal(**self.options_causales)
        self.texte_commandes = None
        self.demande_acgx = None
        self.prochaine_synthese = 0.

    def _synthetiser_en_fond(self, obs, brief, texte):
        if self.executant is None or not hasattr(self.coach, "modele"):
            return
        if self.demande_acgx is not None:
            generation, t, statut, futur = self.demande_acgx
            if not futur.done():
                return
            self.demande_acgx = None
            if generation == self.generation_vision and 0 <= obs.elapsed_s - t <= 4.:
                try:
                    self.acgx.examiner(futur.result(), statut)
                except (OSError, ValueError, RuntimeError, TypeError):
                    pass
        if self.demande is not None and not self.demande[2].done():
            return
        statut = self.acgx.modele_actif
        if statut is None or len(self.acgx.relecture) < 8 or obs.elapsed_s < self.prochaine_synthese:
            return
        futur = self.executant.submit(
            proposer_par_gemma, self.coach, obs.image, brief, texte, statut[1:], self.acgx.dernier_doute,
        )
        self.demande_acgx = self.generation_vision, obs.elapsed_s, statut, futur
        self.prochaine_synthese = obs.elapsed_s + 8.

    def _choisir_action(self, obs: Observation, outils_disponibles: set[str], doit_demarrer: bool) -> Action:
        texte = str(obs.info.get("controls", ""))
        if texte != self.texte_commandes:
            self.profil = lire_commandes(texte)
            self.texte_commandes = texte
        profil = self.profil
        brief = str(obs.info.get("description", "")).casefold()
        if (
            self.causal and self.tour > 1 and not doit_demarrer and obs.program_left_s <= 0
            and len(profil.directions) >= 2 and {"press_key", "wait"} <= outils_disponibles
            and re.search(r"\b(?:ring|anneau)\b", brief) and re.search(r"\b(?:move|reach)\b", brief)
        ):
            action = self.acgx.choisir(obs, profil)
            if action is not None:
                self._synthetiser_en_fond(obs, brief, texte)
                return profil.filtrer(action, outils_disponibles)
        self.acgx.temps = None
        action = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
        return profil.filtrer(action, outils_disponibles)
