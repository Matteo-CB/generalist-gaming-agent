"""Compétence de combat visuelle, fondée sur les capacités publiques et le rythme des engagements."""
from __future__ import annotations

from math import hypot, log, sqrt

import numpy as np

from agent.commandes import VECTEURS
from agent.dynamiques_causales import BanqueCausale
from agent.suivi_causal import SuiviCausal
from agent.vision_locale import _miniature_rgb


class BarresCombat:
    """Mesure les pertes visibles de remplissage sur des barres stables."""

    def __init__(self):
        self.barres = None
        self.precedent = (None, None)

    @staticmethod
    def repere(image, x0, x1):
        h, w = image.shape[:2]
        candidats = []
        for y in range(3, round(h * .16)):
            ligne = image[y, x0:x1]
            separations = np.flatnonzero(np.max(np.abs(np.diff(ligne, axis=0)), axis=1) > 26) + 1
            for g in np.split(np.arange(len(ligne)), separations):
                if len(g) < .10 * w:
                    continue
                couleur = np.median(ligne[g], axis=0)
                if max(couleur) < 110:
                    continue
                contraste = max(np.median(np.max(np.abs(ligne[g] - image[j, x0:x1][g]), axis=1))
                                for j in (y - 2, y + 2))
                if contraste >= 28:
                    candidats.append((len(g), contraste, y, x0 + int(g[0]), x0 + int(g[-1]) + 1, couleur))
        if not candidats:
            return None
        _, _, y, debut, fin, couleur = max(candidats, key=lambda a: (a[0], a[1]))
        return y, debut, fin, couleur

    def lire(self, image):
        w = image.shape[1]
        if self.barres is None:
            self.barres = tuple(self.repere(image, round(w*a), round(w*b)) for a,b in ((.02,.48),(.52,.98)))
        phases = []
        for repere in self.barres:
            if not repere:
                phases.append(None)
                continue
            y, x0, x1, couleur = repere
            proche = np.max(np.abs(image[y, x0:x1] - couleur), axis=1) <= 37
            phases.append(float(np.mean(proche)))
        delta = [max(0., a-b) if a is not None and b is not None else 0.
                 for a,b in zip(self.precedent, phases, strict=True)]
        self.precedent = tuple(phases)
        return delta


class CombatVisuel:
    def __init__(self, mode="visuel"):
        self.mode = mode
        self.suivi_combat = SuiviCausal()
        self.banque_combat = BanqueCausale()
        self.instant = -1.
        self.mouvement = (0, 0)
        self.tour_combat = 0
        self.adversaire_designe, self.expiration_adversaire = None, -1.
        self.barres_combat = BarresCombat()
        self.expert_combat = "impulsion"
        self.bilan_combat = {"impulsion": [0, 0.], "visuel": [0, 0.]}
        self.bloc_gain = 0.
        self.bloc_age = 0
        self.changements_combat = 0

    def _expert_adaptatif(self, obs):
        image = _miniature_rgb(obs.image, 176)
        if image is None:
            return self.expert_combat
        perdu, inflige = self.barres_combat.lire(image)
        if self.barres_combat.barres[1] is None:
            return "visuel"
        # Les changements de remplissage, et non l'amplitude des touches,
        # estiment l'utilité locale sur une fenêtre d'engagement.
        self.bloc_gain += min(.25, inflige) - .65 * min(.25, perdu)
        self.bloc_age += 1
        if self.bloc_age < 14:
            return self.expert_combat
        stats = self.bilan_combat[self.expert_combat]
        stats[0] += 1
        stats[1] += self.bloc_gain
        total = sum(g[0] for g in self.bilan_combat.values())
        def indice(mode):
            n, gain = self.bilan_combat[mode]
            return (gain / n if n else 0.) + .014 * sqrt(log(1 + total) / (1 + n)) + (.026 if not n else 0.)
        nouveau = max(self.bilan_combat, key=indice)
        if indice(nouveau) > indice(self.expert_combat) + .007:
            self.expert_combat = nouveau
            self.changements_combat += 1
        self.bloc_gain, self.bloc_age = 0., 0
        return self.expert_combat

    def designer_adversaire(self, identifiant, temps):
        self.adversaire_designe, self.expiration_adversaire = identifiant, temps + 1.1

    def _observer(self, obs):
        image = _miniature_rgb(obs.image, 176)
        if image is None:
            return None, None, ()
        contigu = .02 <= obs.elapsed_s - self.instant <= .45 and obs.last_action.get("ok") is True
        self.instant = obs.elapsed_s
        pistes = self.suivi_combat.observer(image)
        self.banque_combat.ajouter(self.suivi_combat, self.mouvement, contigu=contigu)
        influence = self.banque_combat.identifier()
        joueur = pistes.get(influence[1]) if influence else None
        if joueur is None:
            return None, None, ()
        p = joueur.objet
        candidats = [
            t for t in pistes.values() if t.identifiant != joueur.identifiant and t.observations >= 3
            and .15 < t.objet.y < .95 and .015 < t.objet.largeur < .37 and .016 < t.objet.hauteur < .37
            and abs(t.objet.y - p.y) < .33
        ]
        adversaire = min(candidats, key=lambda t: hypot(t.objet.x - p.x, 1.5 * (t.objet.y - p.y)) /
                         max(.4, min(2., t.objet.taille / max(1, p.taille))),
                         default=None)
        if obs.elapsed_s <= self.expiration_adversaire:
            adversaire = next((t for t in candidats if t.identifiant == self.adversaire_designe), adversaire)
        menaces = []
        for t in pistes.values():
            if t.identifiant in (joueur.identifiant, getattr(adversaire, "identifiant", None)) or t.observations < 2:
                continue
            if t.objet.taille > .60 * p.taille or abs(t.objet.y - p.y) > .10:
                continue
            dx, dy = self.suivi_combat.deltas(t)
            if abs(dx) > .015 and (p.x - t.objet.x) * dx > 0 and abs(p.x - t.objet.x) <= 2.5 * abs(dx):
                menaces.append((dx, dy))
        return joueur, adversaire, menaces

    def proposer(self, obs, profil, outils):
        tir = profil.tir
        if not tir or not profil.permet(tir):
            return None
        self.tour_combat += 1
        mode = self._expert_adaptatif(obs) if self.mode == "adaptatif" else self.mode
        if mode in {"fixe", "impulsion"}:
            self.mouvement = (0, 0)
            return profil.action((tir,), outils, phase="combat_tir", duree=200 if mode == "fixe" else 130)
        if mode == "visuel":
            joueur, adversaire, menaces = self._observer(obs)
        else:
            joueur, adversaire, menaces = None, None, ()
        directions = [k for k in profil.directions if VECTEURS[k][0]]
        pas = self.tour_combat - 1
        direction = saute = None
        phase = "combat_tir"
        if menaces and profil.saut:
            saute, phase = profil.saut, "combat_esquive"
        elif joueur and adversaire and directions:
            distance = adversaire.objet.x + adversaire.dx - joueur.objet.x
            separation = max(.035, (adversaire.objet.largeur + joueur.objet.largeur) / 2)
            if abs(distance) > separation:
                direction = next((k for k in directions if VECTEURS[k][0] * distance > 0), None)
                phase = "combat_approche"
            if profil.saut and adversaire.objet.y + .075 < joueur.objet.y and pas % 3 == 0:
                saute = profil.saut
        else:
            # Des impulsions brèves testent la mobilité sans suspendre l'attaque.
            if directions and pas % 18 < 12:
                direction = directions[(pas // 18) % len(directions)]
                phase = "combat_sonde"
            if profil.saut and pas % 7 == 5:
                saute = profil.saut
        combinaison = tuple(dict.fromkeys(t for t in (tir, direction, saute) if t))
        # Réserve au moins un sous-pas sans touche. Un appui continu ne
        # redéclenche pas les attaques qui réagissent au front montant.
        action = profil.action(combinaison, outils, phase=phase, duree=130)
        self.mouvement = VECTEURS.get(direction, (0, 0)) if action is not None and action.tool != "press_key" else (0, 0)
        return action
