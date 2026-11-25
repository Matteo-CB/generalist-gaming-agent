"""Exploration à court terme fondée sur les effets des actions à l'écran."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from math import log, sqrt
from random import Random

import numpy as np
from PIL import Image

from agent.arbitrage_experts import Arbitre, Proposition


class ExplorateurEcran:
    def __init__(self, actions, graine, *, experts=True):
        self.actions = tuple(actions)
        self.alea = Random(graine)
        self.arbitre = Arbitre(actions)
        self.experts = experts
        self.frame = 0
        self.dernier, self.action, self.avant_action = None, None, None
        self.images = deque(maxlen=48)
        self.faits = defaultdict(lambda: [0, 0.])
        self.transitions = defaultdict(Counter)
        self.competences = defaultdict(lambda: [0, 0.])
        self.visites = Counter()
        self.recurrences = 0

    @staticmethod
    def mesurer(image):
        basse = Image.fromarray(image).resize((16, 12), Image.Resampling.BOX)
        return np.asarray(basse, dtype=np.int16)

    def step(self, image, conseil=None):
        visuel = self.mesurer(image)
        signature = (visuel // 48).astype(np.uint8).tobytes()
        self.visites[signature] += 1
        proche = sum(signature == s for s in self.images)
        self.recurrences += proche > 0
        if self.dernier is not None:
            distance = float(np.abs(visuel - self.dernier[1]).mean())
            nouveaute = min(distance / 26, 1.) / (1 + proche / 5)
            avant = self.dernier[0]
            h = self.faits[self.action]
            h[0] += 1
            h[1] += nouveaute
            if len(self.transitions) >= 512:
                self.transitions.clear()
            self.transitions[avant, self.action][signature] += 1
            if self.avant_action is not None:
                c = self.competences[self.avant_action, self.action]
                c[0] += 1
                c[1] += nouveaute
        else:
            nouveaute = 0.
        self.images.append(signature)

        def valeur(a):
            n, gain = self.faits[a]
            return gain / max(n, 1) + .24 * sqrt(log(2 + self.frame) / (1 + n))

        action_memoire = max(self.actions, key=lambda a: valeur(a) + self.alea.random() * .06)
        propositions = [Proposition("memoire", action_memoire, .65, self.frame, 0)]
        if self.experts:
            if self.action is not None and nouveaute > .32:
                propositions.append(Proposition("reflexe", self.action, .72, self.frame, 0))
            for a in self.actions:
                transit = self.transitions.get((signature, a))
                if transit and sum(transit.values()) >= 2:
                    f = transit.most_common(1)[0][0]
                    expansion = 1 / (1 + self.visites[f])
                    propositions.append(Proposition("planification", a, .48 + .35 * expansion, self.frame, 0))
                n, gain = self.competences[self.action, a]
                if n >= 3 and gain / n > .32:
                    propositions.append(Proposition("competence", a, min(.90, .58 + gain / (3 * n)), self.frame, 0))
            if conseil is not None:
                propositions.append(conseil)
        choix = self.arbitre.choisir(propositions, self.frame)
        self.avant_action, self.action = self.action, choix.action
        self.dernier = signature, visuel
        self.frame += 1
        return choix.action
