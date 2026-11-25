"""Modèles causaux appariés et attribution incertaine des rôles visuels."""

from __future__ import annotations

from collections import deque
from math import hypot
import re

import numpy as np

from agent.dynamiques_causales import EstimationCausale

try:
    import cv2
except ImportError:
    cv2 = None


class EstimationIntervention(EstimationCausale):
    """Évalue sur les mêmes vues une dynamique avec et sans commande."""

    def __post_init__(self):
        super().__post_init__()
        self.passif = EstimationCausale(self.inertiel, 0)
        self.ecarts = deque(maxlen=12)
        self.interventions = deque(maxlen=36)

    def ajouter(self, vitesse, commande, delta, *, reserve):
        neutre = (0., 0.)
        if reserve:
            erreur = np.linalg.norm(delta - self.predire(vitesse, commande))
            erreur_passive = np.linalg.norm(delta - self.passif.predire(vitesse, neutre))
            self.ecarts.append((float(erreur_passive - erreur), float(erreur)))
        self.interventions.append(tuple(commande))
        super().ajouter(vitesse, commande, delta, reserve=reserve)
        self.passif.ajouter(vitesse, neutre, delta, reserve=reserve)

    def qualite(self):
        if len(self.ecarts) < 4 or len(set(self.interventions)) < 3:
            return None
        gains, erreurs = np.array(self.ecarts).T
        effet = float(np.linalg.norm(self.poids[1:3]))
        gain = float(gains.mean() - .55 * gains.std() / np.sqrt(len(gains))) - .00035 * self.retard
        return gain, float(erreurs.mean()), effet


class FluxCamera:
    """Estime le mouvement commun de la scène, avec rejet des consensus locaux."""

    def __init__(self):
        self.precedent = None
        self.affine = None
        self.confiance = 0.

    def observer(self, image):
        self.affine = None
        self.confiance = 0.
        if cv2 is None:
            return
        gris = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ancien, self.precedent = self.precedent, gris
        if ancien is None or ancien.shape != gris.shape:
            return
        points = cv2.goodFeaturesToTrack(ancien, 65, .018, 6)
        if points is None or len(points) < 10:
            return
        suivants, ok, _ = cv2.calcOpticalFlowPyrLK(ancien, gris, points, None, winSize=(15, 15), maxLevel=2)
        if suivants is None or ok is None:
            return
        arriere, retour, _ = cv2.calcOpticalFlowPyrLK(gris, ancien, suivants, None, winSize=(15, 15), maxLevel=2)
        if arriere is None or retour is None:
            return
        validite = ok.ravel().astype(bool) & retour.ravel().astype(bool)
        validite &= np.linalg.norm((arriere - points)[:, 0], axis=1) <= 1.
        p, q = points[validite, 0], suivants[validite, 0]
        if len(p) < 8:
            return
        modele, inliers = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.25,
                                                    maxIters=120, refineIters=4)
        if modele is None or inliers is None or not np.isfinite(modele).all():
            return
        masque = inliers.ravel().astype(bool)
        h, w = gris.shape
        selection = p[masque]
        if len(selection) < 7 or masque.mean() < .57 or np.any(np.ptp(selection, axis=0) < (.24*w, .24*h)):
            return
        self.affine = np.diag((1/w, 1/h)) @ modele @ np.diag((w, h, 1))
        self.confiance = float(masque.mean())

    def decalage(self, x, y):
        if self.affine is None:
            return (0., 0.)
        return self.affine @ (x, y, 1.) - (x, y)


def probabilites_roles(logits):
    """Inclut une hypothèse inconnue de log-vraisemblance nulle."""
    scores = np.asarray([0., *logits.values()])
    poids = np.exp(scores - scores.max())
    return dict(zip((None, *logits), poids / poids.sum()))


def probabilites_joueur(pistes, candidats, semantique):
    scores, modeles = {}, {}
    for i, piste in pistes.items():
        options = [(q, m) for m in candidats.get(i, ()) if (q := m.qualite()) is not None]
        options = [(q, m) for q, m in options if q[0] > .001 and q[1] <= .032 and q[2] > .005]
        if not options:
            continue
        (gain, erreur, _), modele = max(options, key=lambda paire: paire[0][0])
        evidence = 4.9 * np.clip(gain / (erreur + .006), 0., 1.1)
        scores[i] = -.5 + evidence + .55 * piste.confiance + (2.5 if semantique.get("J") == i else 0.)
        modeles[i] = modele, erreur
    return probabilites_roles(scores), modeles


def indice_spatial(brief):
    """Un indice relatif public aide à départager, sans affecter la décision seul."""
    parties = re.split(r"[.;\n]", brief.casefold())
    for texte in reversed(parties):
        if not re.search(r"\b(?:exit|goal|destination|target|sortie|but|cible)\b", texte):
            continue
        horizontal = 1 if re.search(r"\b(?:right|droite)\b", texte) else -1 if re.search(r"\b(?:left|gauche)\b", texte) else 0
        vertical = 1 if re.search(r"\b(?:bottom|lower|bas)\b", texte) else -1 if re.search(r"\b(?:top|upper|haut)\b", texte) else 0
        if horizontal or vertical:
            return horizontal, vertical
    return 0, 0


def probabilites_objectif(pistes, joueur, semantique, indice, interactions):
    scores = {}
    for i, piste in pistes.items():
        if i == joueur.identifiant:
            continue
        dx, dy = piste.objet.x - joueur.objet.x, piste.objet.y - joueur.objet.y
        distance = hypot(dx, dy)
        orientation = (indice[0] * dx + indice[1] * dy) / max(distance, .07)
        scores[i] = (-1.9 + .95 * piste.confiance - .3 * distance + .70 * orientation
                     + min(1.5, .55 * interactions.get(i, 0))
                     + (6.1 if i == semantique.get("O") else 0.)
                     - (6. if i == semantique.get("D") else 0.))
    return probabilites_roles(scores)

class ExplorationCamera:
    """Occupe les zones nouvelles quand les commandes déplacent visiblement la caméra."""

    def __init__(self):
        self.modele = EstimationIntervention(True, 0)
        self.position = np.zeros(2)
        self.vitesse = np.zeros(2)
        self.visites = {}
        self.observations = 0
        self.captures_valides = 0
        self.tentatives = 0
        self.echecs = 0

    @staticmethod
    def case(position):
        return tuple(np.floor(np.asarray(position) / .075).astype(int))

    def observer(self, flux, commande, *, valide, explore):
        disponible = flux is not None and flux.affine is not None
        self.captures_valides = self.captures_valides + 1 if disponible else max(0, self.captures_valides - 2)
        if flux is None or flux.affine is None:
            return
        vitesse = -np.asarray(flux.decalage(.5, .5))
        if not np.isfinite(vitesse).all() or np.linalg.norm(vitesse) > .15:
            return
        self.position += vitesse
        case = self.case(self.position)
        self.visites[case] = self.visites.get(case, 0) + 1
        if valide:
            self.observations += 1
            self.modele.ajouter(self.vitesse, commande, vitesse, reserve=self.observations % 4 == 0)
        if explore and valide:
            self.echecs = self.echecs + 1 if np.linalg.norm(vitesse) < .003 else max(0, self.echecs - 1)
        self.vitesse = vitesse

    def commande(self, commandes, reference):
        qualite = self.modele.qualite()
        if (self.captures_valides < 5 or qualite is None or qualite[0] <= .0015 or qualite[1] > .02
                or qualite[2] < .007 or self.echecs >= 5 or self.tentatives >= 36):
            return None
        autorisees = []
        for cle, u in commandes.items():
            v = self.vitesse
            deplacement = np.zeros(2)
            for _ in range(3):
                v = self.modele.predire(v, u)
                deplacement += v
            if np.linalg.norm(deplacement) < .018:
                continue
            destination = self.case(self.position + deplacement)
            visite = self.visites.get(destination, 0)
            autorisees.append((visite, -.8 * float(np.linalg.norm(deplacement)), cle))
        if not autorisees or reference not in commandes:
            return None
        scores = {cle: (cout, signe) for cout, signe, cle in autorisees}
        scores.setdefault(reference, (self.visites.get(self.case(self.position), 0), 0.))
        meilleur = min(scores, key=scores.get)
        if meilleur == reference or scores[reference][0] < scores[meilleur][0] + 2:
            return None
        return meilleur
