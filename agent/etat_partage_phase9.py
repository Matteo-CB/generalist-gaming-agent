"""État visuel partagé, identification causale et contrôle sous incertitude."""

from __future__ import annotations

from collections import Counter, deque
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
from agent.roles_causaux import (EstimationIntervention, ExplorationCamera, FluxCamera, indice_spatial,
                                probabilites_joueur, probabilites_objectif)
from agent.roles_scene import decrire_scene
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
    def __init__(self, detecter=composantes_contraste, *, camera="mediane"):
        self.detecter = detecter
        self.pistes = {}
        self.reserve = {}
        self.prochain = 0
        self.camera = (0., 0.)
        self.mode_camera = camera
        self.flux = FluxCamera() if camera == "flux" else None

    def observer(self, image):
        if self.flux is not None:
            self.flux.observer(image)
        objets = self.detecter(image)[:28]
        couples = []
        for i, p in self.reserve.items():
            cdx, cdy = self.flux.decalage(p.objet.x, p.objet.y) if self.flux is not None else (0., 0.)
            for j, o in enumerate(objets):
                e = p.objet
                if not .47 < o.taille / e.taille < 2.12:
                    continue
                d = hypot(o.x - e.x - .45 * p.dx - .65 * cdx, o.y - e.y - .45 * p.dy - .65 * cdy)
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
        if self.mode_camera != "aucune" and len(mouvements) >= 3:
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
        if self.flux is not None and self.flux.affine is not None:
            dx, dy = self.flux.decalage(piste.objet.x - piste.dx, piste.objet.y - piste.dy)
            return piste.dx - dx, piste.dy - dy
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
    def __init__(self, *, segmentation="contraste", mode="robuste", memoire=True,
                 methode_roles="probabiliste", camera="mediane", causal_actif=False, exploration=False):
        self.suivi = SuiviPartage(objets_visuels if segmentation == "historique" else composantes_contraste,
                                 camera=camera)
        historique = methode_roles == "historique"
        options = {} if historique else {"estimation": EstimationIntervention}
        self.banque = BanqueCausale(inertie=mode != "direct", retard=mode != "direct", **options)
        self.methode_roles = methode_roles
        self.causal_actif = causal_actif
        self.exploration = ExplorationCamera() if exploration else None
        self.sondes = 0
        self.couverture = Counter()
        self.hypotheses_roles = {}
        self.roles_conseilles = {}
        self.conseil_jusqua = -1.
        self.interactions = Counter()
        self.indice = (0, 0)
        self.cache_roles = None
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
        precedentes = self.suivi.pistes
        self.suivi.observer(image)
        if self.exploration is not None:
            explore = precedent is not None and precedent.meta.get("phase") == "acgx9_exploration"
            self.exploration.observer(self.suivi.flux, VECTEURS.get(cle, (0, 0)), valide=valide, explore=explore)
            self.couverture["camera_exploitable"] += self.suivi.flux is not None and self.suivi.flux.affine is not None
        if valide and self.methode_roles != "historique":
            self.noter_interactions(precedentes)
        self.banque.ajouter(self.suivi, VECTEURS.get(cle, (0, 0)), contigu=valide)
        self.tours += 1
        self.temps = obs.elapsed_s
        self.historique.append((obs.elapsed_s, cle, tuple(self.suivi.pistes), valide))
        return True

    def noter_interactions(self, precedentes):
        intervenants = [i for i, r in self.roles.items() if r.get("contrôlé", 0.) > .7]
        if not intervenants:
            return
        joueur = self.suivi.pistes.get(intervenants[0])
        if joueur is None:
            return
        for i, p in precedentes.items():
            if i not in self.suivi.pistes and hypot(p.objet.x - joueur.objet.x, p.objet.y - joueur.objet.y) < .07:
                self.interactions[i] += 1
        self.interactions = Counter({i: n for i, n in self.interactions.items() if i in self.suivi.reserve})

    def identifier_roles(self):
        if self.methode_roles == "historique":
            return self.identifier_roles_historiques()
        if self.cache_roles is None or self.cache_roles[0] != self.tours:
            self.cache_roles = self.tours, self.identifier_roles_probabilistes()
        return self.cache_roles[1]

    def identifier_roles_probabilistes(self):
        pistes = self.suivi.pistes
        indices = self.roles_conseilles if self.temps is not None and self.temps <= self.conseil_jusqua else {}
        indices = {role: i for role, i in indices.items() if i in pistes and pistes[i].observations >= 2}
        controle, modeles = probabilites_joueur(pistes, self.banque.candidats, indices)
        self.hypotheses_roles = {"contrôlé": controle}
        self.roles = {i: {"contrôlé": p} for i, p in controle.items() if i is not None}
        i = max(controle, key=controle.get)
        if i is None or controle[i] < .71:
            self.cible = None
            return None
        if self.identification is None:
            self.identification = self.tours
            self.evenements.append(("commande_identifiee", self.tours, i))
        self.couverture["joueur_identifie"] += 1
        joueur = pistes[i]
        objectifs = probabilites_objectif(pistes, joueur, indices, self.indice, self.interactions)
        self.hypotheses_roles["objectif"] = objectifs
        for j, p in objectifs.items():
            if j is not None:
                self.roles.setdefault(j, {})["objectif"] = p
        j = max(objectifs, key=objectifs.get)
        if j is None or objectifs[j] < .72:
            self.cible = None
            return None
        self.couverture["cible_identifiee"] += 1
        self.cible = j
        return joueur, pistes[j], *modeles[i]

    def identifier_roles_historiques(self):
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
        mouvement_cible = (None if self.methode_roles == "historique" else
                           np.clip(self.suivi.deltas(cible), -.07, .07))
        couts = np.asarray([couts_terrain((m,), plans, vecteurs, delta, vitesse, self.banque.commandes,
                                        vitesse_cible=mouvement_cible) for m in modeles])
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

    def proposer_sonde(self, reference, profil, outils):
        if (not self.causal_actif or self.sondes >= 6 or self.identification is not None
                or not 5 <= self.tours <= 30 or self.tours % 3 or len(self.suivi.pistes) < 2
                or reference.meta.get("phase") not in {"navigation", "attente", "acgx_sonde"}):
            return reference
        comptes = Counter(cle for _, cle, _, valide in self.historique if valide)
        touches = [c for c in profil.directions if profil.permet(c)]
        if not touches:
            return reference
        touche = min(touches, key=lambda c: (comptes[c], c))
        if comptes[touche] >= 2 or touche == reference.params.get("key"):
            return reference
        action = profil.action((touche,), outils, duree=130, phase="acgx9_sonde")
        if profil.verifier(action, outils):
            self.sondes += 1
            return action
        return reference

    def explorer_hors_champ(self, reference, profil, outils):
        if self.exploration is None or self.cible is not None or reference.meta.get("phase") not in {
            "navigation", "attente", "acgx_sonde"
        }:
            return reference
        commandes = {c: VECTEURS[c] for c in profil.directions if c in VECTEURS and profil.permet(c)}
        commandes[None] = (0, 0)
        touche = self.exploration.commande(commandes, reference.params.get("key"))
        if touche is None:
            return reference
        action = profil.action((touche,), outils, duree=160, phase="acgx9_exploration")
        if not profil.verifier(action, outils):
            return reference
        self.exploration.tentatives += 1
        return action

    def verifier_effet(self, action):
        if not self.memoire or self.derniere is None or self.derniere.meta.get("phase") != "acgx9_plan":
            return
        jeton = (action[0].identifiant, self.derniere.params.get("key"))
        if hypot(*self.suivi.deltas(action[0])) < .003 and jeton[1] is not None:
            self.risque[jeton] = min(.035, self.risque.get(jeton, 0.) + .006)
            self.evenements.append(("progression_absente", self.tours, jeton))
        elif jeton in self.risque:
            self.risque[jeton] *= .8


def candidat_partage_phase9(base, *, segmentation="contraste", mode="robuste", memoire=True,
                            methode_roles="probabiliste", camera="mediane", causal_actif=False,
                            superviseur=True, exploration=False):
    class CandidatPartage(base):
        def reinitialiser_vision(self):
            ancienne = getattr(self, "demande_partage", None)
            if ancienne is not None:
                ancienne[1].cancel()
            super().reinitialiser_vision()
            self.etat_partage = EtatPartage(segmentation=segmentation, mode=mode, memoire=memoire,
                                           methode_roles=methode_roles, camera=camera, causal_actif=causal_actif,
                                           exploration=exploration)
            self.texte_partage = None
            self.profil_partage = None
            self.demande_partage = None
            self.prochain_conseil_partage = 0.

        def _conseiller_partage(self, obs, brief, controles, etat):
            if not superviseur or methode_roles == "historique" or self.executant is None or not hasattr(self.coach, "modele"):
                return
            if self.demande_partage is not None:
                origine, futur = self.demande_partage
                if not futur.done():
                    return
                self.demande_partage = None
                if 0 <= obs.elapsed_s - origine <= 2.8:
                    try:
                        roles = futur.result()
                    except (OSError, RuntimeError, TypeError, ValueError):
                        roles = {}
                    if roles:
                        etat.roles_conseilles = roles
                        etat.conseil_jusqua = origine + 3.5
                        etat.couverture["conseil_recu"] += 1
                else:
                    etat.couverture["conseil_perime"] += 1
            if obs.elapsed_s < self.prochain_conseil_partage or len(etat.suivi.pistes) < 2 or etat.tours < 6:
                return
            pistes = sorted(etat.suivi.pistes.values(), key=lambda p: (-p.observations, p.identifiant))[:18]
            positions = [[p.identifiant, round(p.objet.x, 3), round(p.objet.y, 3),
                          round(p.dx, 3), round(p.dy, 3)] for p in pistes]
            # Le même exécuteur garde un seul appel GPU à la fois. Une demande de
            # rôles en attente peut ainsi passer après le conseil déjà lancé.
            futur = self.executant.submit(decrire_scene, self.coach, obs.image, brief, controles, positions,
                                          "Identified tracks mark visible objects only. O is the location to reach.",
                                          annoter=True)
            self.demande_partage = obs.elapsed_s, futur
            self.prochain_conseil_partage = obs.elapsed_s + 4.
            etat.couverture["conseil_demande"] += 1

        def _choisir_action(self, obs, outils_disponibles, doit_demarrer):
            reference = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
            etat = self.etat_partage
            brief = str(obs.info.get("description", ""))
            if (doit_demarrer or obs.program_left_s > 0 or not {"press_key", "wait"} <= outils_disponibles
                    or not objectif_spatial_public(brief)):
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
            etat.indice = indice_spatial(brief) if methode_roles != "historique" else (0, 0)
            self._conseiller_partage(obs, brief, texte, etat)
            etat.couverture["observe"] += 1
            if (etat.memoire and etat.historique[-1][-1] and etat.cible is not None
                    and (identites := etat.identifier_roles()) is not None and not identites[2].retard):
                etat.verifier_effet(identites)
            proposition = etat.proposer(profil, reference)
            if methode_roles != "historique" and reference.meta.get("phase") not in {
                "navigation", "attente", "repli", "acgx_sonde", "commande_repli"
            }:
                proposition = None
            action = arbitrer_partage(proposition, reference, profil, outils_disponibles)
            etat.couverture["propositions"] += proposition is not None
            if action is reference:
                action = etat.explorer_hors_champ(reference, profil, outils_disponibles)
            if action is reference:
                action = etat.proposer_sonde(reference, profil, outils_disponibles)
            etat.appliquees += action is not reference
            etat.compter(action)
            return action

    return CandidatPartage
