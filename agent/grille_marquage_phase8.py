"""Mark inferred hazards when the public objective explicitly asks for marks."""
from __future__ import annotations

import re

from agent.capacites_visuelles_phase8 import GrilleRevelation


class GrilleAvecMarquage(GrilleRevelation):
    def __init__(self):
        super().__init__()
        self.marques=set()

    def marquer(self,plateau,murs,info):
        controles=str(info.get("controls",""))
        description=str(info.get("description",""))
        objectif=description.split("Public task objective:",1)[-1]
        if not re.search(r"\b(?:right click|right-click)\b",controles,re.I):
            return None
        if not re.search(r"\b(?:flag|mark)\b",objectif,re.I):
            return None
        options=(murs|self.deductions)-self.marques
        if not options:
            return None
        cible=min(options)
        self.marques.add(cible)
        return cible
