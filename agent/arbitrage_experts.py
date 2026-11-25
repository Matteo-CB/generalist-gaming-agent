"""Sélection d'experts à partir de propositions bornées et datées."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite


EXPERTS = frozenset({"reflexe", "planification", "memoire", "neuronal", "competence"})


@dataclass(frozen=True)
class Proposition:
    expert: str
    action: int | str
    confiance: float
    frame: int
    validite: int


class Arbitre:
    def __init__(self, actions, marge=.08):
        self.actions = frozenset(actions)
        self.marge = marge
        self.dernier = None
        self.selections = Counter()
        self.rejets = Counter()

    def choisir(self, propositions, frame):
        valides = []
        for p in propositions:
            if (
                p.expert in EXPERTS and type(p.action) in (str, int) and p.action in self.actions
                and 0 <= frame - p.frame <= p.validite
                and isfinite(p.confiance) and 0 <= p.confiance <= 1
            ):
                valides.append(p)
            else:
                self.rejets[p.expert] += 1
        if not valides:
            self.dernier = None
            return None
        choix = max(valides, key=lambda p: p.confiance + self.marge * (p.expert == self.dernier))
        self.dernier = choix.expert
        self.selections[choix.expert] += 1
        return choix
