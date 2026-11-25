"""Résolution de dépendances entre passage, inventaire et interaction."""

from __future__ import annotations

from heapq import heappop, heappush

from agent.competences_spatiales import AgentSpatial
from agent.competences_visuelles import NORD_EST_SUD_OUEST, RAMASSABLE, TRAVERSABLE, ajouter
from agent.memoire_evenements import MemoireConditionnelle


PASSAGES = {"fermee", "verrouillee"}
MOBILES = RAMASSABLE | {"cle"}
OPERATIONS = {"objectif_direct", "deposer_objet_invalide", "dependances", "explorer", "memoire"}
SIGNES = {"objet_infirme", "mains_occupees", "passage_observe", "stagnation"}
SELECTION = ["cascade", "objectif_direct", "deposer_objet_invalide", "dependances", "memoire"]


def compiler_selection(arbre):
    limite = 32

    def lire(n, profondeur):
        nonlocal limite
        limite -= 1
        if limite < 0 or profondeur > 5:
            raise ValueError("Contrôleur hors du budget de structure.")
        if isinstance(n, str) and n in OPERATIONS:
            return n
        if type(n) is list and 3 <= len(n) <= 7 and n[0] == "cascade":
            return "cascade", *(lire(f, profondeur + 1) for f in n[1:])
        if type(n) is list and len(n) == 4 and n[0] == "si" and type(n[1]) is str and n[1] in SIGNES:
            return "si", n[1], lire(n[2], profondeur + 1), lire(n[3], profondeur + 1)
        raise ValueError("Instruction de contrôle inconnue.")

    return lire(arbre, 0)


def composante(cellules, origine, sans=None):
    vus = {origine}
    file = [origine]
    for y, x in file:
        for dy, dx in NORD_EST_SUD_OUEST:
            q = y + dy, x + dx
            if q != sans and q in cellules and q not in vus:
                vus.add(q)
                file.append(q)
    return vus


def chemin_conditionnel(carte, origine, cibles):
    """Pénalise les cellules nécessitant une interaction ou une ressource."""
    file = [(0, origine)]
    precedents = {origine: None}
    distances = {origine: 0}
    while file:
        cout, p = heappop(file)
        if cout != distances[p]:
            continue
        if p in cibles:
            chemin = []
            while precedents[p] is not None:
                chemin.append(p)
                p = precedents[p]
            return chemin[::-1]
        for dy, dx in NORD_EST_SUD_OUEST:
            q = p[0] + dy, p[1] + dx
            tuile = carte.get(q, ("inconnu", 0))[0]
            if tuile in TRAVERSABLE:
                suivant = cout + 1
            elif tuile in MOBILES | PASSAGES and q not in cibles:
                suivant = cout + 6
            elif q in cibles:
                suivant = cout + 1
            else:
                continue
            if suivant < distances.get(q, float("inf")):
                distances[q], precedents[q] = suivant, p
                heappush(file, (suivant, q))
    return []


class AgentAffordances(AgentSpatial):
    """Replanifie depuis la carte après chaque effet réellement observé."""

    def __init__(self, arbre, *, depot_planifie=True, retour_objectif=True, selection=None):
        super().__init__(arbre)
        self.depot_planifie = depot_planifie
        self.retour_objectif = retour_objectif
        self.liberees = set()
        self.objets_non_finaux = set()
        self.charge_non_finale = False
        self.essai_objectif = None
        self.selection = compiler_selection(SELECTION if selection is None else selection)

    def _observer(self, vue):
        attente, ancienne_charge = self.suspension, self.poche
        super()._observer(vue)
        if attente and self.poche != ancienne_charge:
            p, _, action = attente
            if action == 3:
                self.charge_non_finale = p in self.objets_non_finaux or (self.retour_objectif and p == self.essai_objectif)
                if self.charge_non_finale:
                    self.objets_non_finaux.discard(p)
                    self.diagnostics["objectif_infirme"] += 1
            elif action == 4 and self.charge_non_finale:
                self.objets_non_finaux.add(p)
                self.charge_non_finale = False
        self.essai_objectif = None

    def _outil(self, nom):
        if nom == "objet" and self.retour_objectif and self.sous_but == "ramasser":
            if self.poche[0] != "vide":
                return None
            cibles = self._cibles(RAMASSABLE) - self.objets_non_finaux
            return self._atteindre(cibles, action=3)
        if (
            nom == "deposer" and self.depot_planifie and self.sous_but == "ramasser"
            and self.poche[0] == "cle" and self._cibles({"ouverte"})
        ):
            pas = self._deposer_hors_chemin(())
            if pas is not None:
                self.diagnostics["depot_cle_sans_coupure"] += 1
            return pas
        return super()._outil(nom)

    def _deposer_hors_chemin(self, chemin):
        if not self.depot_planifie:
            return super()._outil("deposer")
        a_proteger = set(chemin) | self.liberees | {self.etat[:2]}
        depart = self.etat[:2]
        accessibles = composante(self._cibles(TRAVERSABLE), depart)
        libres = (self._cibles({"sol"}) & accessibles) - a_proteger
        passages = self._cibles(PASSAGES | {"ouverte"})
        libres = {q for q in libres if not any(
            (q[0] + y, q[1] + x) in passages for y, x in NORD_EST_SUD_OUEST
        ) and len(composante(accessibles, depart, sans=q)) == len(accessibles) - 1}
        return self._atteindre(libres, action=4)

    def _plan_dependances(self):
        if self.sous_but not in {"but", "ramasser"}:
            return None
        cibles = self._cibles({"but"}) if self.sous_but == "but" else set()
        cibles = cibles or self._cibles(PASSAGES)
        chemin = chemin_conditionnel(self.carte, self.etat[:2], cibles)
        for p in chemin:
            nature, couleur = self.carte[p]
            if nature in TRAVERSABLE:
                continue
            if nature in MOBILES:
                # Libérer la route avant de chercher ou de transporter une autre ressource.
                if self.poche[0] != "vide":
                    if not self.depot_planifie:
                        return None
                    pas = self._deposer_hors_chemin(chemin)
                    if pas is not None:
                        self.diagnostics["depot_avant_obstacle"] += 1
                    return pas
                pas = self._atteindre({p}, action=3)
                if pas is not None:
                    self.liberees.add(p)
                    self.diagnostics["degagement"] += 1
                return pas
            if nature in PASSAGES:
                if nature == "verrouillee" and self.poche != ("cle", couleur):
                    cles = {q for q, tuile in self.carte.items() if tuile == ("cle", couleur)}
                    if not cles:
                        return None
                    if self.poche[0] != "vide":
                        if not self.depot_planifie:
                            return None
                        return self._deposer_hors_chemin(chemin)
                    pas = self._atteindre(cles, action=3)
                    if pas is not None:
                        self.diagnostics["acquisition_cle"] += 1
                    return pas
                pas = self._atteindre({p}, action=5)
                if pas is not None:
                    self.diagnostics["passage_ouvert"] += 1
                return pas
        return None

    def _cible_directe(self):
        if self.sous_but == "ramasser" and (pas := self._outil("objet")) is not None:
            if pas == 3:
                self.essai_objectif = ajouter(self.etat)
            return pas

    def _deposer_objet_invalide(self):
        if self.charge_non_finale and self.poche[0] != "vide":
            chemin = chemin_conditionnel(self.carte, self.etat[:2], self._cibles(PASSAGES))
            return self._deposer_hors_chemin(chemin)

    def _executer(self, n):
        operations = {
            "objectif_direct": self._cible_directe, "deposer_objet_invalide": self._deposer_objet_invalide,
            "dependances": self._plan_dependances, "explorer": self._frontiere,
            "memoire": lambda: super(AgentAffordances, self)._executer(n),
        }

        def executer(branche):
            if isinstance(branche, str):
                return operations[branche]()
            op, *arguments = branche
            if op == "cascade":
                return next((pas for enfant in arguments if (pas := executer(enfant)) is not None), None)
            signe, positif, negatif = arguments
            conditions = {"objet_infirme": self.charge_non_finale, "mains_occupees": self.poche[0] != "vide",
                          "passage_observe": bool(self._cibles(PASSAGES)), "stagnation": self.vues[self.etat] > 2}
            return executer(positif if conditions[signe] else negatif)

        return executer(self.selection)


class AgentAffordancesApprises(AgentAffordances):
    """Apprend les effets vérifiables d'une interaction adjacente sur la vue RGB."""

    def __init__(self, arbre):
        super().__init__(arbre)
        self.memoire_conditionnelle = MemoireConditionnelle((3, 4, 5), 7)
        self.derniere_interaction = None

    def _predicats_visibles(self, position):
        devant = self.carte.get(position)
        if devant is None:
            return None
        nature, attribut = devant
        occupe = self.poche[0] != "vide"
        return (int(occupe) | (int(occupe and self.poche[1] == attribut) << 1)
                | (int(nature in MOBILES) << 2) | (int(nature == "verrouillee") << 3)
                | (int(nature == "fermee") << 4) | (int(nature == "ouverte") << 5)
                | (int(nature == "sol") << 6))

    def _observer(self, vue):
        super()._observer(vue)
        if self.derniere_interaction is None:
            return
        position, avant, action, competence = self.derniere_interaction
        self.derniere_interaction = None
        apres = self._predicats_visibles(position)
        if apres is None:
            return
        self.memoire_conditionnelle.observer_effet(avant, action, apres)
        self.diagnostics["effets_appris"] += avant != apres
        if competence is not None:
            succes = competence.verifie(avant, apres)
            self.diagnostics["competences_confirmees"] += succes
            self.diagnostics["competences_contredites"] += not succes

    def _executer(self, n):
        reference = super()._executer(n)
        position = ajouter(self.etat)
        avant = self._predicats_visibles(position)
        if avant is None:
            return reference
        competence = None
        if (reference in (None, 1, 2) and self.vues[self.etat] >= 3 and avant & (8 | 16)
                and self.sous_but in {"but", "ramasser"}):
            options = [r for r in self.memoire_conditionnelle.competences_applicables(avant, 32)
                       if r.commande == 5 and r.soutien >= 2]
            if options:
                competence = max(options, key=lambda r: r.soutien)
                self.diagnostics["competences_appliquees"] += 1
                reference = competence.commande
        if reference in (3, 4, 5):
            self.derniere_interaction = position, avant, reference, competence
        return reference
