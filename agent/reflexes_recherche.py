"""Interprète de contrôleurs visuels déclaratifs pour le laboratoire."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from agent.protocole import Action
from agent.vision_locale import _miniature_rgb


COULEURS = {
    "cyan": (24, 220, 230), "orange": (250, 138, 31), "rose": (244, 73, 157),
    "vert": (114, 220, 53), "bleu": (68, 124, 245), "jaune": (245, 224, 47),
}
DIRECTIONS = np.array([(x, y) for x in (0, -1, 1) for y in (0, -1, 1)], dtype=float)
INDICES_PAS = np.arange(len(DIRECTIONS))
BRIEF = re.compile(r"you are the (\w+) disc.+?reach the (\w+) (?:ring|marker)", re.IGNORECASE)


@dataclass(frozen=True)
class Politique:
    loi: str = "pd"
    filtre: str = "brut"
    anticipation: str = "aucune"
    identification: str = "continue"
    freinage: int = 2
    horizon: int = 3

    CHOIX: ClassVar[dict[str, tuple]] = {
        "loi": ("directe", "pd", "predictive", "hybride"),
        "filtre": ("brut", "lisse"),
        "anticipation": ("aucune", "vitesse"),
        "identification": ("fixe", "continue", "rapide"),
        "freinage": (1, 2, 4, 6),
        "horizon": (2, 3, 5),
    }

    def __post_init__(self) -> None:
        for nom, options in self.CHOIX.items():
            valeur = getattr(self, nom)
            if type(valeur) is not type(options[0]) or valeur not in options:
                raise ValueError(f"Instruction déclarative invalide : {nom}")

    @classmethod
    def lire(cls, specification: dict) -> Politique:
        if type(specification) is not dict or set(specification) != set(cls.CHOIX):
            raise ValueError("La politique doit présenter exactement les champs de sa grammaire.")
        return cls(**specification)


class ReflexeVisuel:
    """Pilote clavier à retour visuel avec identification optionnelle en ligne."""

    def __init__(self, politique: Politique) -> None:
        self.politique = politique
        self.dernier_temps = -1.0
        self.reinitialiser()

    def reinitialiser(self) -> None:
        self.position = None
        self.cible = None
        self.action = np.zeros(2)
        self.vitesse = np.zeros(2)
        self.vitesse_cible = np.zeros(2)
        self.modele = np.array([[.55 / 12, 0], [0, .55 / 12], [.032, 0], [0, .032], [0, 0]])
        self.covariance = np.eye(5) * 8
        self.observations = 0
        self.zone_perdue = 0

    def step(self, obs, outils) -> Action:
        if obs.elapsed_s < self.dernier_temps or (obs.elapsed_s == self.dernier_temps and not obs.last_action):
            self.reinitialiser()
        self.dernier_temps = obs.elapsed_s
        info = obs.info
        controles = str(info.get("controls", "")).lower()
        brief = BRIEF.search(str(info.get("description", "")))
        autorises = {outil.name for outil in outils}
        if not brief or not ({"hold_keys", "press_key"} & autorises) or not ("arrow" in controles or "wasd" in controles):
            return Action("skip", {}, {"phase": "recherche_repli"})
        couleurs = [COULEURS.get(n.lower()) for n in brief.groups()]
        if None in couleurs or couleurs[0] == couleurs[1]:
            return Action("skip", {}, {"phase": "recherche_repli"})
        image = _miniature_rgb(obs.image, 96)
        positions = self._repere(image, couleurs)
        if positions is None:
            self.zone_perdue += 1
            if self.zone_perdue >= 2:
                self.reinitialiser()
            self.action = np.zeros(2)
            return Action("skip", {}, {"phase": "recherche_repli"})
        self.zone_perdue = 0
        position, cible = positions
        self._observer(position, cible, not obs.last_action or obs.last_action.get("ok") is True)
        mouvement = self._choisir(cible - position, "hold_keys" in autorises)
        self.action = mouvement
        x, y = mouvement
        droite, gauche, bas, haut = ("d", "a", "s", "w") if "wasd" in controles else (
            "ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp",
        )
        touches = [touche for signe, touche in ((x, droite), (-x, gauche), (y, bas), (-y, haut)) if signe > 0]
        meta = {"phase": "recherche_" + self.politique.loi}
        if not touches:
            return Action("skip", {}, meta)
        if "hold_keys" in autorises:
            return Action("hold_keys", {"keys": touches, "duration_ms": 180}, meta)
        return Action("press_key", {"key": touches[0], "hold_ms": 180}, meta)

    @staticmethod
    def _repere(image, couleurs):
        if image is None:
            return None
        positions = []
        hauteur, largeur = image.shape[:2]
        distances = [np.max(np.abs(image - np.asarray(couleur, dtype=np.int16)), axis=2) for couleur in couleurs]
        for distance, autre in (distances, distances[::-1]):
            ys, xs = np.nonzero((distance <= 76) & (distance < autre))
            if len(xs) < 4 or len(xs) > .1 * hauteur * largeur:
                return None
            if np.ptp(xs) > .22 * largeur or np.ptp(ys) > .22 * hauteur:
                return None
            positions.append(np.array([(xs.mean() + .5) / largeur, (ys.mean() + .5) / hauteur]))
        return positions

    def _observer(self, position, cible, action_confirmee: bool) -> None:
        if self.position is not None:
            vitesse = position - self.position
            delta_cible = cible - self.cible
            self.vitesse_cible = delta_cible if np.linalg.norm(delta_cible) < .1 else np.zeros(2)
            if (
                action_confirmee and np.linalg.norm(vitesse) < .16
                and self.politique.loi in ("predictive", "hybride")
                and self.politique.identification != "fixe"
            ):
                signal = np.r_[self.vitesse * 12, self.action, 1.0]
                prediction = signal @ self.modele
                oubli = .88 if self.politique.identification == "rapide" else .97
                projection = self.covariance @ signal
                gain = projection / (oubli + signal @ projection)
                self.modele += np.outer(gain, np.clip(vitesse - prediction, -.14, .14))
                self.covariance = (self.covariance - np.outer(gain, projection)) / oubli
                self.observations += 1
            if self.politique.filtre == "lisse":
                self.vitesse = .55 * self.vitesse + .45 * vitesse
            else:
                self.vitesse = vitesse
        self.position, self.cible = position, cible

    def _choisir(self, erreur, diagonales: bool):
        p = self.politique
        disponibles = INDICES_PAS if diagonales else INDICES_PAS[np.abs(DIRECTIONS).sum(axis=1) <= 1]
        vecteurs = DIRECTIONS[disponibles]
        if p.anticipation == "vitesse":
            erreur = erreur + np.clip(self.vitesse_cible * p.horizon, -.16, .16)
        if p.loi == "predictive" or p.loi == "hybride" and self.observations >= 5:
            vitesse = np.broadcast_to(self.vitesse, vecteurs.shape).copy()
            trajet = np.zeros_like(vitesse)
            inertie = self.modele[:2] * 12
            commande = vecteurs @ self.modele[2:4] + self.modele[4]
            for _ in range(p.horizon):
                vitesse = np.clip(vitesse @ inertie + commande, -.11, .11)
                trajet += vitesse
            distance = ((erreur - trajet) ** 2).sum(axis=1)
            frein = np.square(vitesse).sum(axis=1) * .22 * p.freinage
            return vecteurs[np.argmin(distance + frein + .00045 * np.abs(vecteurs).sum(axis=1))]
        if p.loi != "directe":
            erreur = erreur - p.freinage * self.vitesse
        valeur = vecteurs @ erreur - .022 * np.abs(vecteurs).sum(axis=1)
        return vecteurs[np.argmax(valeur)]
