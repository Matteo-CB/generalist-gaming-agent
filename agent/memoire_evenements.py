"""Apprend des effets sur des prédicats observés sans vocabulaire de jeu imposé."""

from __future__ import annotations

from collections import Counter, defaultdict, deque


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
