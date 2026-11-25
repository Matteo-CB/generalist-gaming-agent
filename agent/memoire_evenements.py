"""Apprend des effets sur des prédicats observés sans vocabulaire de jeu imposé."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass


class MemoireEvenements:
    def __init__(self, actions):
        if not 1 <= len(actions) <= 9:
            raise ValueError("Espace d'interaction hors budget.")
        self.actions = tuple(actions)
        self.transitions = defaultdict(Counter)
        self.effets = defaultdict(Counter)
        self.visites = Counter()
        self.precedent = None
        self.chemins = 0

    def _modele(self, etat, action):
        connus = self.transitions.get((etat, action))
        if connus:
            autre, compte = connus.most_common(1)[0]
            return autre, compte >= 1
        if not self.effets[action]:
            return None, False
        scores = []
        for avant, apres in self.effets[action]:
            distance = (avant ^ etat).bit_count()
            if distance <= 1:
                scores.append((distance, avant, apres, self.effets[action][avant, apres]))
        if not scores:
            return None, False
        d, avant, apres, compte = min(scores)
        reponse = etat ^ (avant ^ apres)
        return reponse, d == 0 or compte >= 2

    def choisir(self, etat, cible):
        self.visites[etat] += 1
        if self.precedent:
            avant, action = self.precedent
            self.transitions[avant, action][etat] += 1
            if avant != etat:
                self.effets[action][avant, etat] += 1
        file = deque([(etat, None, 0)])
        vus = {etat}
        essais = []
        while file and len(vus) <= 64:
            situation, premier, cout = file.popleft()
            if (situation & cible) == cible and premier is not None:
                self.chemins += 1
                self.precedent = etat, premier
                return premier
            for action in self.actions:
                precedent = premier if premier is not None else action
                effectif = self.transitions.get((situation, action))
                apres, certain = self._modele(situation, action)
                manque = (cible & ~situation).bit_count()
                if effectif is None:
                    progres = max(0, manque - (cible & ~(apres if apres is not None else situation)).bit_count())
                    essais.append((cout + .16 * manque - .55 * progres + .006 * self.visites[situation],
                                  len(self.effets[action]) * -.005, precedent))
                if apres is not None and certain and apres not in vus:
                    vus.add(apres)
                    file.append((apres, precedent, cout + 1))
        if essais:
            _, _, action = min(essais)
        else:
            action = min(self.actions, key=lambda a: sum(self.transitions[etat, a].values()))
        self.precedent = etat, action
        return action

@dataclass(frozen=True)
class CompetenceConditionnelle:
    commande: int
    requis: int
    exclus: int
    efface: int
    produit: int
    soutien: int

    @property
    def conditions(self):
        return self.requis, self.exclus, self.efface, self.produit

    def predit(self, etat):
        if (etat & self.requis) == self.requis and not etat & self.exclus:
            return (etat & ~self.efface) | self.produit
        return None

    def verifie(self, avant, apres):
        return self.predit(avant) == apres


class MemoireConditionnelle:
    """Infère des préconditions binaires depuis des événements répétés et leurs contre-exemples."""

    def __init__(self, actions, largeur):
        if not 1 <= len(actions) <= 9 or not 1 <= largeur <= 12:
            raise ValueError("Espace d'interaction hors budget.")
        self.actions = tuple(actions)
        self.masque = (1 << largeur) - 1
        self.largeur = largeur
        self.observations = {a: deque(maxlen=72) for a in actions}
        self.regles = {a: () for a in actions}
        self.exact = defaultdict(Counter)
        self.effectif = Counter()
        self.precedent = None
        self.chemins = 0
        self.revisions = 0

    def _induire(self, a):
        # Plusieurs effets peuvent correspondre à une même commande.
        journal = self.observations[a]
        effets = Counter((p & ~q, q & ~p) for p, q in journal if p != q)
        hypotheses = []
        for (efface, produit), n in effets.items():
            if n < 2:
                continue
            succes = [p for p, q in journal if (p & ~q, q & ~p) == (efface, produit)]
            echecs = [p for p, q in journal if (p & ~q, q & ~p) != (efface, produit)]
            presents = absents = self.masque
            for p in succes:
                presents &= p
                absents &= ~p
            signes = [(1 << i, bool(presents & (1 << i))) for i in range(self.largeur)
                      if (presents | absents) & (1 << i)]
            requis = exclus = 0
            while echecs and signes:
                bit, vrai = max(signes, key=lambda kv: sum(bool(p & kv[0]) != kv[1] for p in echecs))
                filtres = [p for p in echecs if bool(p & bit) == vrai]
                if len(filtres) == len(echecs):
                    break
                signes.remove((bit, vrai))
                if vrai:
                    requis |= bit
                else:
                    exclus |= bit
                echecs = filtres
            if not echecs:
                hypotheses.append(CompetenceConditionnelle(a, requis, exclus, efface, produit, n))
        return tuple(hypotheses)

    def _predire(self, e, a):
        connus = self.exact.get((e, a))
        if connus:
            v, n = connus.most_common(1)[0]
            return v if n * 2 > connus.total() else None
        candidats = {v for regle in self.regles[a] if (v := regle.predit(e)) is not None}
        return next(iter(candidats)) if len(candidats) == 1 else None

    def observer_effet(self, avant, action, apres):
        self.exact[avant, action][apres] += 1
        self.effectif[action] += 1
        self.observations[action].append((avant, apres))
        precedent = self.regles[action]
        self.regles[action] = self._induire(action)
        self.revisions += (tuple(r.conditions for r in precedent) !=
                           tuple(r.conditions for r in self.regles[action]))

    def competences_applicables(self, etat, objectif):
        return tuple(r for regles in self.regles.values() for r in regles
                     if (apres := r.predit(etat)) is not None and (apres & objectif) == objectif
                     and self._predire(etat, r.commande) == apres)

    def choisir(self, etat, cible):
        if self.precedent is not None:
            avant, a = self.precedent
            self.observer_effet(avant, a, etat)
        file = deque([(etat, None, 0)])
        vus = {etat}
        explorations = []
        while file and len(vus) <= 64:
            e, premier, profondeur = file.popleft()
            if (e & cible) == cible and premier is not None:
                self.chemins += 1
                self.precedent = etat, premier
                return premier
            if profondeur >= 6:
                continue
            for a in self.actions:
                racine = a if premier is None else premier
                v = self._predire(e, a)
                observations = self.exact.get((e, a))
                if v is not None and v not in vus:
                    file.append((v, racine, profondeur + 1))
                    vus.add(v)
                if not observations:
                    nouveaute = 1 / (1 + self.effectif[a])
                    manque = (cible & ~e).bit_count()
                    explorations.append((.88 * profondeur + .64 * manque - 1.1 * nouveaute
                                          - .30 * (v is not None and v != e), racine))
        if explorations:
            _, action = min(explorations)
        else:
            action = min(self.actions, key=lambda a: (self.exact[etat, a].total(), self.effectif[a]))
        self.precedent = etat, action
        return action
