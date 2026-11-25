"""Ajustement local sur rupture du modèle d'une seule entité."""

from __future__ import annotations

import numpy as np

from agent.dynamiques_causales import BanqueCausale


class BanqueAdaptative(BanqueCausale):
    def __init__(self, *, rupture=True):
        super().__init__()
        self.rupture = rupture
        self.cumul = 0.
        self.actif = None
        self.alertes = []

    def ajouter(self, suivi, commande, *, contigu):
        if self.rupture and contigu and self.actif:
            i, modele = self.actif
            if i in self.vitesses and i in suivi.pistes and suivi.pistes[i].observations >= 2:
                delta = np.asarray(suivi.deltas(suivi.pistes[i]))
                courant = commande if modele.retard == 0 else self.commandes[-modele.retard]
                erreur = float(np.linalg.norm(delta - modele.predire(self.vitesses[i], courant)))
                if np.linalg.norm(delta) < .13:
                    q = modele.qualite()
                    reference = max(.009, q[1] if q else .017)
                    self.cumul = max(0., .94 * self.cumul + min(.10, erreur) - reference - .014)
                    if self.cumul > .091 and q is not None and i in self.candidats:
                        for m in self.candidats[i]:
                            m.cov *= 12.
                            m.test.clear()
                            m.nombre = 4
                        self.alertes.append((self.instant, i))
                        self.cumul = 0.
        elif not contigu:
            self.cumul = 0.
        super().ajouter(suivi, commande, contigu=contigu)
