"""Arbitrage de compétences avec référence explicite et progrès différé."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import log, sqrt
from random import Random


@dataclass(frozen=True)
class OffreCompetence:
    nom: str
    applicabilite: float
    progres_attendu: float
    confiance: float
    risque: float
    cout_ms: float
    engagement: int
    terminaison: str
    repli: str


class PortefeuilleCombat:
    reference = "impulsion"
    modes = ("impulsion", "visuel", "fixe")

    def __init__(self, strategie):
        self.strategie = strategie
        self.rng = Random(80117)
        self.instant = 0
        self.historique_combat = deque(maxlen=18)
        self.stats_combat = defaultdict(lambda: [0., 0., 0.])
        self.deficit = 0.
        self.en_cours, self.contexte_en_cours = self.reference, "stable"
        self.expiration = 0
        self.changements = 0

    def credit(self, inflige, perdu, *, valide):
        self.instant += 1
        if not valide:
            self.historique_combat.clear()
            return
        if not self.historique_combat or max(inflige, perdu) > .38:
            return
        # Le score de la barre peut arriver après l'effet de l'entrée.
        # Deux horizons de crédit, plus de poids aux impulsions qui précèdent.
        valeur = min(.20, inflige) - .7 * min(.20, perdu)
        if inflige < .004 and perdu < .004:
            valeur = 0.
        credit = tuple(self.historique_combat)[-5:]
        for j, (contexte, expert) in enumerate(reversed(credit), 1):
            poids = (2. if j in (2, 3) else 1.) / (len(credit) + min(2, max(0, len(credit) - 1)))
            data = self.stats_combat[contexte, expert]
            decroissance = .985 if self.strategie == "ucb_actualise" else 1.
            data[0] = decroissance * data[0] + poids
            data[1] = decroissance * data[1] + poids * valeur
            data[2] = decroissance * data[2] + poids * valeur * valeur
        if self.en_cours != self.reference:
            self.deficit += max(0., perdu - inflige)
        else:
            self.deficit = max(0., self.deficit - .007)

    def choisir(self, offres, contexte, *, terminer=False):
        disponibles = {o.nom: o for o in offres if o.applicabilite >= .5 and o.risque < .35}
        if self.reference not in disponibles:
            return None
        resultat = self.reference
        choix_libre = self.instant >= self.expiration or terminer or self.en_cours not in disponibles
        if not choix_libre and not (self.strategie == "conservateur" and self.deficit > .14):
            return self.en_cours
        if self.strategie == "deterministe" and contexte == "pression" and "visuel" in disponibles:
            resultat = "visuel"
        if self.strategie in {"thompson","ucb","ucb_actualise","conservateur"}:
            total = sum(self.stats_combat[contexte,k][0] for k in disponibles)
            def indice(k):
                offre = disponibles[k]
                n, cumul, _ = self.stats_combat[contexte,k]
                prior = offre.confiance * offre.progres_attendu - offre.risque
                if self.strategie == "thompson":
                    preuves = min(80., n)
                    estime = max(.02, min(.98, .5 + 3 * cumul / max(1., n)))
                    return self.rng.betavariate(2 + preuves*estime, 2 + preuves*(1-estime)) + prior*.16
                return cumul/max(1.,n) + .02 * sqrt(log(2+total)/(1+n)) + prior*.028
            if self.strategie == "conservateur":
                base = self.stats_combat[contexte,self.reference][0]
                if self.instant >= 24 and base >= 8 and self.deficit <= .09:
                    alternatif = max(disponibles, key=indice)
                    n, r, q = self.stats_combat[contexte,alternatif]
                    nr, rr, _ = self.stats_combat[contexte,self.reference]
                    apprentissage = n < 9 and self.instant % 5 == 0
                    incertitude = sqrt(max(0., q/max(n,1.) - (r/max(n,1.))**2)/max(n,1.))
                    utile = n >= 9 and r/n - incertitude >= rr/nr + .001
                    if apprentissage or utile:
                        resultat = alternatif
            else:
                resultat = max(disponibles, key=indice)
                if self.en_cours in disponibles and indice(resultat) < indice(self.en_cours) + .002:
                    resultat = self.en_cours
        self.changements += resultat != self.en_cours
        self.en_cours, self.contexte_en_cours = resultat, contexte
        offre = disponibles[resultat]
        self.expiration = self.instant + offre.engagement
        return resultat

    def enregistrer_acte(self, contexte, expert):
        self.historique_combat.append((contexte, expert))
