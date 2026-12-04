"""Phase 24 confirmation arm refined after the paired ablation."""

from collections import Counter
from dataclasses import replace
import math
import re

from agent.perception22 import direction22
from agent.phase21 import lire21
from agent.phase24 import AgentPhase24, Suivi24, VECTEURS24, champs24, direction_exposee24


TIR_BRIEF_FINAL24 = re.compile(r"\b(?:shoot(?:s|ing)?|fir(?:e|es|ing)|weapons?|projectiles?)\b", re.I)
INVERSION_FINAL24 = re.compile(r"\b(?:invert(?:ed|ing)?|inversion|remap(?:ped|ping)?|rotat(?:ed|ion))\b", re.I)


def cosine24(a,b):
    norme=math.hypot(*a)*math.hypot(*b)
    return (a[0]*b[0]+a[1]*b[1])/norme if norme else 0.


class SuiviFinal24(Suivi24):
    """Publish abnormal controls only if the opposing input has the opposing effect."""

    def controles(self):
        if self.avatar is None:
            return ""
        sens=self._sens(self.avatar)
        preuves=[]
        for cle,(dx,dy,n) in sorted(sens.items(),key=lambda item:-item[1][2]):
            v=VECTEURS24[cle]
            oppose=(-v[0],-v[1])
            comparables=[val[:2] for nom,val in sens.items() if VECTEURS24[nom]==oppose]
            produit=cosine24((dx,dy),v)
            if any(cosine24((dx,dy),val)>=.75 for val in comparables):
                continue
            reciproque=any(cosine24((dx,dy),val)<=-.8 for val in comparables)
            if produit<.72 and not reciproque:
                continue
            label=" [INVERTED]" if produit<=-.8 else " [REMAPPED]" if produit<.72 else ""
            preuves.append(f"{cle}->{direction22(dx,dy).upper()}{label}")
        return ", ".join(preuves[:8])


def grouper_pointeur24(ops):
    retenues=[]
    for op in ops:
        if (retenues and retenues[-1].nom=="viser" and retenues[-1].xy is not None
                and retenues[-1].xy==op.xy and op.nom=="tenir" and op.touches and op.boutons):
            retenues.pop()
        retenues.append(op)
    return retenues


class AgentPhase24Final(AgentPhase24):
    def _nouvelle(self):
        super()._nouvelle()
        if self.controles_causaux:
            self.suivi=SuiviFinal24()
        self.dernier_reset24=-120.

    def _fin_de_vie(self,*args,**kwargs):
        avant=self.suivi
        super()._fin_de_vie(*args,**kwargs)
        if self.controles_causaux and self.suivi is not avant:
            self.suivi=SuiviFinal24()

    def step(self,obs,tools):
        self.controles_final24=str((getattr(obs,"info",None) or {}).get("controls", ""))
        return super().step(obs,tools)

    def _hybride24(self):
        return super()._hybride24() and bool(TIR_BRIEF_FINAL24.search(getattr(self,"controles_final24","")))

    def _noter24(self,texte,t,quand,cle,raison):
        champs=champs24(texte,hybride=self.garde_hybride and self._hybride24())
        controles=self.suivi.controles()
        if "[INVERTED]" not in controles and "[REMAPPED]" not in controles:
            for k in ("PLAN","CONTROLS_NOTE"):
                if INVERSION_FINAL24.search(champs.get(k,"")):
                    del champs[k]
                    self.p24["hypotheses_controles_ecartees"]+=1
        super()._noter24("\n".join(f"{k}: {v}" for k,v in champs.items()),t,quand,cle,raison)

    def _garder_reset24(self,ops,t):
        if self._inactif22():
            return ops
        risques={k.lower() for k in self.risques22 if k not in VECTEURS24}
        danger=self.suivi.contact(t)
        secours=(self.jeu_t is not None and t-self.jeu_t>=20. and t-self.dernier_reset24>=120.
                 and self.memoire.record_score()<=0 and not self.scene.camera and danger is None
                 and (self.scene.delta or 0.)<.002)
        resultat=[]
        for op in ops:
            touches=tuple(k for k in op.touches if k.lower() not in risques)
            if touches==op.touches:
                resultat.append(op)
            elif secours and not touches and not op.boutons and op.nom in ("appui","tenir") and len(op.touches)==1:
                resultat.extend(lire21(f"tap {op.touches[0]}"))
                self.dernier_reset24=t
                secours=False
            else:
                self.p24["resets_ecartes"]+=1
                if touches or op.boutons:
                    resultat.append(replace(op,touches=touches))
        return resultat

    def _contourner24(self,ops,t,cle):
        if not ops or any(op.boutons or len(op.touches)!=1 or op.nom not in ("appui","tenir") for op in ops):
            return ops
        touches={op.touches[0] for op in ops}
        cle_bloquee=direction_exposee24(touches)
        if (len(touches)!=1 or not cle_bloquee or self.scene.delta>=.002 or self.suivi.contact(t) is not None
                or cle_bloquee not in self._blocage_courant24(t,cle)):
            return ops
        vx,vy=VECTEURS24[cle_bloquee]
        vains=set(self.blocage24.ts())
        candidats=[k for k in self.directions if k not in vains and k not in self.risques22
                   and vx*VECTEURS24[k][0]+vy*VECTEURS24[k][1]==0]
        if not candidats:
            return ops[:1]
        compte=Counter(k for e in list(self.journal)[-6:] for op in e["prog"] for k in op.touches)
        self.p24["contournements"]+=1
        k=min(candidats,key=compte.__getitem__)
        return lire21(f"hold {k} 200" if getattr(self,"rapide24",False) else f"tap {k}")

    def _envoyer(self,ops,mode,largeur,hauteur,t,cle,*,reflexion=False):
        if mode in ("acteur","repete","secours"):
            mod=grouper_pointeur24(ops)
            self.p24["visees_redondantes"]+=len(ops)-len(mod)
            mod=self._garder_reset24(mod,t)
            if self.contournement and mode=="acteur":
                mod=self._contourner24(mod,t,cle)
            ops=mod if mod or not ops else lire21("wait 50")
        return super()._envoyer(ops,mode,largeur,hauteur,t,cle,reflexion=reflexion)
