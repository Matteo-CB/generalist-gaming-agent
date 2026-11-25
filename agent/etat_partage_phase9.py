"""État visuel partagé, identification causale et contrôle sous incertitude."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite
import re

import numpy as np

from agent.commandes import VECTEURS
from agent.commandes_phase7 import capacites_publiques
from agent.dynamiques_causales import BanqueCausale
from agent.interception_visuelle import ObjetVisuel, objets_visuels
from agent.planification_terrain import couts_terrain
from agent.protocole import Action
from agent.vision_locale import _miniature_rgb

try:
    from scipy import ndimage
except ImportError:
    ndimage = None


def composantes_contraste(image):
    """Préserve la géométrie lors d'une permutation des canaux et des teintes."""
    if ndimage is None or min(image.shape[:2]) < 48:
        return ()
    h, w = image.shape[:2]
    fond = np.median(image[::4, ::4], axis=(0, 1))
    contraste = np.max(np.abs(image - fond), axis=2)
    seuil = max(28., float(np.quantile(contraste[::3, ::3], .55)) + 20.)
    masque = contraste >= seuil
    if not .001 < masque.mean() < .32:
        return ()
    etiquettes, n = ndimage.label(masque)
    tailles = np.bincount(etiquettes.ravel(), minlength=n + 1)
    morceaux = ndimage.find_objects(etiquettes)
    indices = sorted(range(1, n + 1), key=lambda i: (-tailles[i], i))[:28]
    objets = []
    for i in indices:
        if tailles[i] < 7:
            break
        y, x = morceaux[i - 1]
        largeur, hauteur = x.stop - x.start, y.stop - y.start
        if largeur > w * .73 or hauteur > h * .73:
            continue
        objets.append(ObjetVisuel((x.start + x.stop - 1) / (2 * w),
                                 (y.start + y.stop - 1) / (2 * h),
                                 largeur / w, hauteur / h, int(tailles[i])))
    return tuple(objets)


@dataclass(frozen=True)
class ObjetPartage:
    identifiant: int
    objet: ObjetVisuel
    observations: int
    dx: float = 0.
    dy: float = 0.
    acceleration: tuple[float, float] = (0., 0.)
    absent: int = 0

    @property
    def confiance(self):
        return min(1., self.observations / 4) / (1 + self.absent)


class SuiviPartage:
    def __init__(self, detecter=composantes_contraste):
        self.detecter = detecter
        self.pistes = {}
        self.reserve = {}
        self.prochain = 0
        self.camera = (0., 0.)

    def observer(self, image):
        objets = self.detecter(image)[:28]
        couples = []
        for i, p in self.reserve.items():
            for j, o in enumerate(objets):
                e = p.objet
                if not .47 < o.taille / e.taille < 2.12:
                    continue
                d = hypot(o.x - e.x - .45 * p.dx, o.y - e.y - .45 * p.dy)
                d += .85 * (abs(o.largeur - e.largeur) + abs(o.hauteur - e.hauteur))
                if d <= .115:
                    couples.append((d + .014 * p.absent, i, j))
        visibles, pris = {}, set()
        for _, i, j in sorted(couples):
            if i in visibles or j in pris:
                continue
            p, o = self.reserve[i], objets[j]
            dx = (o.x - p.objet.x) / (1 + p.absent)
            dy = (o.y - p.objet.y) / (1 + p.absent)
            observations = p.observations + 1 if not p.absent else 1
            visibles[i] = ObjetPartage(i, o, observations, dx, dy, (dx - p.dx, dy - p.dy))
            pris.add(j)
        mouvements = [(p.dx, p.dy) for p in visibles.values() if p.observations >= 2]
        self.camera = (0., 0.)
        if len(mouvements) >= 3:
            xy = np.asarray(mouvements)
            m = np.median(xy, axis=0)
            if np.mean(np.linalg.norm(xy - m, axis=1) <= .012) > .60:
                self.camera = tuple(m)
        for j, o in enumerate(objets):
            if j not in pris:
                self.prochain += 1
                visibles[self.prochain] = ObjetPartage(self.prochain, o, 1)
        absents = {i: ObjetPartage(i, p.objet, p.observations, p.dx, p.dy, p.acceleration, p.absent + 1)
                   for i, p in self.reserve.items() if i not in visibles and p.absent < 2}
        self.pistes = visibles
        self.reserve = {**visibles, **absents}

    def deltas(self, piste):
        return piste.dx - self.camera[0], piste.dy - self.camera[1]


@dataclass(frozen=True)
class PropositionPartagee:
    touche: str | None
    gain: float
    incertitude: float
    risque: float


def arbitrer_partage(proposition, reference, profil, outils):
    """Exige un gain inférieur estimé positif et vérifie la commande indépendamment."""
    if proposition is None or not all(isfinite(x) for x in (proposition.gain, proposition.incertitude,
                                                            proposition.risque)):
        return reference
    if not (proposition.gain > proposition.incertitude + proposition.risque + .012):
        return reference
    if proposition.touche is None:
        action = Action("wait", {"duration_ms": 160}, {"phase": "acgx9_plan"})
    else:
        action = profil.action((proposition.touche,), outils, duree=160, phase="acgx9_plan")
    return action if profil.verifier(action, outils) else reference


def objectif_spatial_public(texte):
    """Détecte une demande de déplacement, indépendamment du nom et de la forme des objets."""
    demande = re.search(r"\b(?:reach|navigate to|move (?:to|toward)|guide .{0,35} to|atteindre|rejoindre)\b", texte, re.I)
    danger = re.search(r"\b(?:avoid|dodge|shoot|attack|unlock|jump|eviter|éviter|sauter|déverrouiller)\b", texte, re.I)
    return bool(demande and not danger)


class EtatPartage:
    def __init__(self, *, segmentation="contraste", mode="robuste", memoire=True):
        self.suivi = SuiviPartage(objets_visuels if segmentation == "historique" else composantes_contraste)
        self.banque = BanqueCausale(inertie=mode != "direct", retard=mode != "direct")
        self.mode = mode
        self.memoire = memoire
        self.historique = deque(maxlen=16)
        self.evenements = deque(maxlen=48)
        self.derniere = None
        self.temps = None
        self.identification = None
        self.tours = 0
        self.appliquees = 0
        self.roles = {}
        self.cible = None
        self.risque = {}

    def compter(self, action):
        self.derniere = action

    def invalider(self):
        self.temps = None
        self.derniere = None

    def observer(self, obs):
        image = _miniature_rgb(obs.image, 144)
        if image is None:
            self.invalider()
            return False
        precedent = self.derniere
        reponse = obs.last_action
        valide = (precedent is not None and self.temps is not None and
                  .025 <= obs.elapsed_s - self.temps <= .48 and reponse.get("ok") is True and
                  not reponse.get("dropped") and not reponse.get("replaced") and
                  reponse.get("tool", precedent.tool) == precedent.tool and
                  precedent.tool in {"press_key", "wait"})
        cle = precedent.params.get("key") if valide else None
        self.suivi.observer(image)
        self.banque.ajouter(self.suivi, VECTEURS.get(cle, (0, 0)), contigu=valide)
        self.tours += 1
        self.temps = obs.elapsed_s
        self.historique.append((obs.elapsed_s, cle, tuple(self.suivi.pistes), valide))
        return True

    def identifier_roles(self):
        principal = self.banque.identifier()
        if principal is None:
            return None
        gain, i, modele, erreur = principal
        secondaire = self.banque.identifier(i)
        if secondaire is not None and secondaire[0] >= .76 * gain:
            return None
        joueur = self.suivi.pistes[i]
        stables = [
            p for j, p in self.suivi.pistes.items() if j != i and p.confiance >= .75
            and 1.75 <= p.objet.taille / joueur.objet.taille <= 21
            and max(p.objet.largeur, p.objet.hauteur) <= .22
            and .38 <= p.objet.largeur / p.objet.hauteur <= 2.6
            and hypot(*self.suivi.deltas(p)) <= .014
        ]
        self.roles = {i: {"contrôlé": min(.99, gain / (gain + erreur + .004))}}
        if self.identification is None:
            self.identification = self.tours
            self.evenements.append(("commande_identifiee", self.tours, i))
        if len(stables) != 1:
            self.cible = None
            return None
        cible = stables[0]
        self.roles[cible.identifiant] = {"objectif": cible.confiance}
        if self.cible != cible.identifiant:
            self.evenements.append(("objectif_distingue", self.tours, cible.identifiant))
        self.cible = cible.identifiant
        return joueur, cible, modele, erreur

    def proposer(self, profil, reference):
        identites = self.identifier_roles()
        if identites is None or reference.tool not in {"press_key", "wait"}:
            return None
        joueur, cible, modele, erreur = identites
        commandes = (None, *profil.directions)
        cle = reference.params.get("key") if reference.tool == "press_key" else None
        if cle not in commandes:
            return None
        pos = np.array((joueur.objet.x, joueur.objet.y))
        delta = np.array((cible.objet.x, cible.objet.y)) - pos
        if np.linalg.norm(delta) < .063:
            return None
        horizon = 1 if self.mode == "direct" else modele.retard + (4 if modele.inertiel else 2)
        vecteurs = np.array([VECTEURS.get(c, (0, 0)) for c in commandes])
        plans = np.zeros((2 * len(commandes), horizon), dtype=int)
        plans[:len(commandes), 0] = np.arange(len(commandes))
        plans[len(commandes):] = np.arange(len(commandes))[:, None]
        modeles = [modele]
        if self.mode == "robuste":
            modeles.extend(m for m in self.banque.candidats[joueur.identifiant] if m is not modele
                           and (q := m.qualite()) is not None and q[1] <= 1.20 * erreur + .002
                           and q[0] > .0018 and q[2] > .006)
        vitesse = np.array(self.suivi.deltas(joueur))
        couts = np.asarray([couts_terrain((m,), plans, vecteurs, delta, vitesse, self.banque.commandes)
                            for m in modeles])
        couts = np.minimum(*np.split(couts, 2, axis=1))
        reference_i = commandes.index(cle)
        if reference.tool == "press_key" and not 120 <= reference.params.get("hold_ms", 160) <= 230:
            return None
        gains = couts[:, reference_i, None] - couts
        imin = int(np.argmax(gains.min(axis=0)))
        if imin == reference_i:
            return None
        incertitude = float(gains[:, imin].mean() - gains[:, imin].min()) + min(.04, erreur * horizon)
        mouvement = modele.predire(vitesse, vecteurs[imin])
        prochain = pos + mouvement
        # Une interaction inconnue ou une sortie du champ doit préserver la référence.
        risque = .08 if any(p < .045 or p > .955 for p in prochain) else 0.
        if self.memoire:
            risque += self.risque.get((joueur.identifiant, commandes[imin]), 0.)
        return PropositionPartagee(commandes[imin], float(gains[:, imin].mean()), incertitude, risque)

    def verifier_effet(self, action):
        if not self.memoire or self.derniere is None or self.derniere.meta.get("phase") != "acgx9_plan":
            return
        jeton = (action[0].identifiant, self.derniere.params.get("key"))
        if hypot(*self.suivi.deltas(action[0])) < .003 and jeton[1] is not None:
            self.risque[jeton] = min(.035, self.risque.get(jeton, 0.) + .006)
            self.evenements.append(("progression_absente", self.tours, jeton))
        elif jeton in self.risque:
            self.risque[jeton] *= .8


def candidat_partage_phase9(base, *, segmentation="contraste", mode="robuste", memoire=True):
    class CandidatPartage(base):
        def reinitialiser_vision(self):
            super().reinitialiser_vision()
            self.etat_partage = EtatPartage(segmentation=segmentation, mode=mode, memoire=memoire)
            self.texte_partage = None
            self.profil_partage = None

        def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
            reference = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
            etat = self.etat_partage
            if (doit_demarrer or obs.program_left_s > 0 or not {"press_key", "wait"} <= outils_disponibles
                    or not objectif_spatial_public(str(obs.info.get("description", "")))):
                etat.invalider()
                return reference
            texte = str(obs.info.get("controls", ""))
            if texte != self.texte_partage:
                self.texte_partage = texte
                self.profil_partage = capacites_publiques(texte)
            profil = self.profil_partage
            if len(profil.directions) < 2 or not etat.observer(obs):
                etat.invalider()
                return reference
            if (etat.memoire and etat.historique[-1][-1] and etat.cible is not None
                    and (identites := etat.identifier_roles()) is not None and not identites[2].retard):
                etat.verifier_effet(identites)
            proposition = etat.proposer(profil, reference)
            action = arbitrer_partage(proposition, reference, profil, outils_disponibles)
            etat.appliquees += action is not reference
            etat.compter(action)
            return action

    return CandidatPartage
