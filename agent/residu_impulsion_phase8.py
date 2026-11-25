"""Episode-local residual for the vertical reflex, with prequential fallback."""
from __future__ import annotations

from collections import deque

import numpy as np

from agent.capacites_visuelles_phase8 import ImpulsionVisuelle


class ImpulsionResiduelle(ImpulsionVisuelle):
    def __init__(self):
        super().__init__()
        self.rls=np.eye(4)*3.
        self.coefficients=np.zeros(4)
        self.erreurs=deque(maxlen=24)
        self.audite=None
        self.instant=None
        self.actif=False

    def prevoir(self,y,vitesse,h,t):
        base=super().prevoir(y,vitesse,h,t)/h
        y0=y/h
        a=self.audite
        if a is not None:
            origine,dernier,modele,variables=a
            if .060<t-origine<.150 and abs(y0-dernier)<.13:
                erreur=y0-dernier
                if abs(erreur)<.085:
                    self.erreurs.append(abs(erreur)-abs(y0-modele))
                    axe=self.rls@variables
                    gain=axe/(.99+variables@axe)
                    self.coefficients+=gain*(erreur-self.coefficients@variables)
                    self.rls=(self.rls-np.outer(gain,axe))/.99
        age=min(1.,max(0.,t-self.derniere_impulsion))
        variables=np.array([1.,max(-.26,min(.30,vitesse/h)),age,age*age])
        correction=float(np.clip(self.coefficients@variables,-.026,.026))
        residu=base+correction
        confiance=len(self.erreurs)>=10 and float(np.mean(self.erreurs))>.0013
        self.actif=confiance and abs(correction)<.024
        self.instant=(t,base,residu,variables)
        return (residu if self.actif else base)*h

    def proposer(self,a,t,cle):
        self.instant=None
        self.actif=False
        action=super().proposer(a,t,cle)
        self.audite=self.instant if action and action.tool=="wait" else None
        if action and self.actif:
            action.meta["phase"]="impulsion_residuelle" if action.tool=="press_key" else "attente_residuelle"
        return action
