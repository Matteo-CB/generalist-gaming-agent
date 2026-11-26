"""Phase 14B vision-first controller for general browser games."""
from __future__ import annotations

import io
import re
from collections import deque
from concurrent.futures import Future
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from agent.phase12 import fraction_mouvement12
from agent.phase13b import GAME_OVER13B, intention13b, vision13b
from agent.phase13c import compiler13c, preparer_plan13c
from agent.phase14 import AgentSSE14, trajectoires14
from agent.protocole import Action


CLIC_PUR14B=280
RAYON_VETO14B=45
REPRISE14B=re.compile(r"\b(?:retry|restart|try again|play again)\b",re.I)


def compiler14b(plan, cap, ops, w, h, held=()):
    action=compiler13c(plan,cap,ops,w,h,held)
    if not action or action.tool!="sequence" or len(plan)!=1:
        return action
    intent=intention13b(plan[0],cap.cles.values(),ops)
    if not intent or intent[0] or not intent[1] or intent[1][0] not in {"c","r"}:
        return action
    pas=[dict(p) for p in action.params["steps"]]
    pas[-1]["duration_ms"]=CLIC_PUR14B-sum(p["duration_ms"] for p in pas[:-1])
    return cap.verifier(Action("sequence",{"steps":pas},{"phase":"clic14b"}),w,h)


def boutons14b(image):
    """Return salient high-contrast regions as optional normalized click hints."""
    pixels=np.asarray(image.convert("L").resize((120,72),Image.Resampling.BILINEAR),dtype=np.int16)
    dx=np.abs(np.diff(pixels,axis=1,prepend=pixels[:,:1]))
    dy=np.abs(np.diff(pixels,axis=0,prepend=pixels[:1]))
    contraste=(dx+dy).reshape(9,8,10,12).mean(axis=(1,3))
    contraste[:3,:]=0
    contraste[:,(0,-1)]=0
    points=[]
    for k in np.argsort(-contraste,axis=None,kind="stable"):
        y,x=divmod(int(k),10)
        if contraste[y,x]<6:
            break
        p=(int((x+.5)*100),int((y+.5)*1000/9))
        if all((p[0]-u)**2+(p[1]-v)**2>=115**2 for u,v in points):
            points.append(p)
            if len(points)==4:
                break
    return points


class VetoClic14B:
    def __init__(self):
        self.points=deque(maxlen=24)

    def bloquer(self, point, t):
        self.points.append((t,point))

    def refuse(self, point, t):
        return any(t-instant<=12. and (point[0]-p[0])**2+(point[1]-p[1])**2<=RAYON_VETO14B**2
                   for instant,p in self.points)


class Menu14B:
    def __init__(self):
        self.mouvements=deque(maxlen=3)
        self.derniere_activite=0.
        self.declencheur=None
        self.transition=None
        self.start_macro14b=None
        self.veto=VetoClic14B()

    def probable(self,t):
        return (t<10. and len(self.mouvements)==3 and sum(self.mouvements)/3<.004
                or t-self.derniere_activite>=3.)

    def enregistrer(self,plan,point,vue,t):
        if vue is not None and (point or self.probable(t)):
            self.declencheur=(plan,point,vue,t,self.probable(t))
            self.transition=None

    def observer(self,vue,delta,t):
        self.mouvements.append(delta)
        if delta>=.004:
            self.derniere_activite=t
        if delta>.12:
            self.veto.points.clear()
        if self.declencheur is None or vue is None:
            return
        plan,point,avant,debut,menu=self.declencheur
        age=t-debut
        if age<.19:
            return
        effet=fraction_mouvement12(avant,vue)
        if menu and effet>.12 and self.transition is None:
            self.transition=t
            return
        if self.transition is not None and t>self.transition and delta>=.004:
            self.start_macro14b=tuple(plan)
            self.declencheur=None
        elif (age>=.40 and self.transition is None) or age>=1.4:
            if point and effet<.002:
                self.veto.bloquer(point,t)
            self.declencheur=None


def scene_riche14b(image):
    e=np.asarray(image.resize((32,24),Image.Resampling.BOX),dtype=np.uint16)
    q=e//48
    hist=np.bincount((q[:,:,0]*36+q[:,:,1]*6+q[:,:,2]).ravel(),minlength=216)
    return np.sort(hist)[-3:].sum()<.92*e.shape[0]*e.shape[1]


def tracer14b(image, cadre):
    d=ImageDraw.Draw(image,"RGBA")
    h,w=cadre[-1].shape
    echelle=np.asarray(image.size,dtype=float)/(w,h)
    for ancien,now in trajectoires14(cadre):
        delta=now-ancien
        longueur=float(np.linalg.norm(delta))
        if longueur<.8:
            continue
        direction=delta/longueur
        cible=(now+direction*min(13.,1.5*longueur))*echelle
        point=now*echelle
        perpendiculaire=np.array([-direction[1],direction[0]])
        d.line([tuple(ancien*echelle),tuple(point),tuple(cible)],fill=(241,241,241,94),width=1)
        for cote in (-1,1):
            pointe=cible+(-2.2*direction+cote*1.1*perpendiculaire)*echelle
            d.line([tuple(pointe),tuple(cible)],fill=(244,244,244,115),width=1)
    return image


class AgentPhase14B(AgentSSE14):
    marge_prefetch13b=.25
    prompt_acteur13b=AgentSSE14.prompt_acteur13b+(
        " MENU_CANDIDATES are optional button hints; choose visually and avoid failed regions. "
        "Click once for each intended interaction. When a menu blocks play, look for a start or retry control."
    )

    def etat13b(self):
        super().etat13b()
        self.sse14=deque(maxlen=2048)
        self.menu14b=Menu14B()
        self.frames14b=deque(maxlen=3)
        self.trail_ms14=deque(maxlen=2048)
        self.menu_ms14=deque(maxlen=2048)
        self.dernier_plan14b=None
        self.compteur_flux14b=0
        self.image_menu14b=None
        self.points_menu14b=()
        self.menu_vue13b=None

    def _acteur_disponible13b(self):
        return not self.a_venir and not self.coach_venir

    def _observer13b(self,obs,t):
        avant=self.precedent_visuel
        super()._observer13b(obs,t)
        vue=self.precedent_visuel
        delta=fraction_mouvement12(avant,vue)
        if vue is not None:
            self.frames14b.append(np.asarray(vue,dtype=np.uint8))
        self.menu14b.observer(vue,delta,t)
        self.image_menu14b=obs.image
        n=len(self.sse14)
        if n!=self.compteur_flux14b:
            self.compteur_flux14b=n
            see=self.sse14[-1].get("see","")
            if GAME_OVER13B.search(see or "") or REPRISE14B.search(see or "") and self.menu14b.probable(t):
                self.etat_semantique="GAME_OVER"

    def _prompts13b(self,obs):
        stable,dyn=super()._prompts13b(obs)
        t=float(obs.elapsed_s)
        if self.ops12 and self.image_menu14b and self.menu14b.probable(t):
            if self.menu_vue13b is None or fraction_mouvement12(self.menu_vue13b,self.precedent_visuel)>.025:
                debut=perf_counter()
                with Image.open(io.BytesIO(self.image_menu14b)) as im:
                    im.draft("L",(120,72))
                    self.points_menu14b=boutons14b(im)
                self.menu_ms14.append(1000*(perf_counter()-debut))
                self.menu_vue13b=self.precedent_visuel
            clics=[f"c{x},{y}" for x,y in self.points_menu14b if not self.menu14b.veto.refuse((x,y),t)]
            if clics and "c" in self.ops12:
                dyn+="\nMENU_CANDIDATES: "+" ".join(clics)
        veto=[f"{p[0]},{p[1]}" for instant,p in self.menu14b.veto.points if t-instant<=12.]
        if veto:
            dyn+="\nAVOID_NOW: click sectors "+" ".join(dict.fromkeys(veto[-4:]))
        return stable,dyn

    def _soumettre_acteur13b(self,*args):
        if not hasattr(self.vlm,"opener"):
            return self.executant.submit(self._vision_acteur13b,*args)
        signal=Future()
        cadres=tuple(self.frames14b)
        metriques=self.trail_ms14

        def rendu(jpeg,souris,pointeur,viewport):
            image=vision13b(jpeg,souris,pointeur,viewport)
            debut=perf_counter()
            activer=len(cadres)==3 and (souris or scene_riche14b(image))
            if activer:
                tracer14b(image,cadres)
            metriques.append(1000*(perf_counter()-debut))
            return image

        self.executant.submit(self._lire_flux14,signal,self.sse14,*args,rendu=rendu)
        return signal

    def _point14b(self,plan):
        if len(plan)!=1:
            return None
        intention=intention13b(plan[0],self.cap.cles.values(),self.ops12)
        if intention and not intention[0] and intention[1] and intention[1][0] in {"c","r"}:
            return intention[1][1][0]
        return None

    def _compiler_plan_acteur13b(self,plan,w,h,held):
        touches=self.cap.cles.values()
        precedent=self.effet13b.precedent
        bloque=()
        if precedent and self.effet13b.repetitions>=2 and len(precedent[0])==1:
            intent=intention13b(precedent[0][0],touches,self.ops12)
            if intent and intent[1] is None:
                bloque=intent[0]
        plan=preparer_plan13c(plan,touches,self.ops12,bloque)
        action=compiler14b(plan,self.cap,self.ops12,w,h,held)
        return plan,action

    def _macro_applicable13b(self,action,plan,reste):
        point=self._point14b(plan)
        if point and self.menu14b.veto.refuse(point,self.dernier_temps):
            self.statistiques["veto_clic14b"]+=1
            return Action("skip",{},{"phase":"veto_clic14b"})
        if action.tool!="skip" and reste>.05 and tuple(plan)==self.dernier_plan14b:
            return Action("skip",{},{"phase":"maintien14b"})
        return action

    def _apres_macro13b(self,obs,action,plan,t,maintenant,w,h,reste):
        if action.tool!="skip":
            self.dernier_plan14b=tuple(plan)
            point=self._point14b(plan)
            if plan!=["wait"]:
                self.menu14b.enregistrer(plan,point,self.precedent_visuel,t)
        if reste<=.45:
            self._suivante13b(obs,t,maintenant,w,h,reste)
        elif action.tool!="skip":
            self._coach13b(obs,t,maintenant,reste)

    def _proposer_relance13b(self,t,w,h,reste):
        plan=self.menu14b.start_macro14b
        if (not plan or reste>.05 or self.etat_semantique!="GAME_OVER" or t-self.derniere_relance13b<5.
                or not self.menu14b.probable(t)):
            return None
        point=self._point14b(plan)
        if point and self.menu14b.veto.refuse(point,t):
            return None
        if action:=compiler14b(list(plan),self.cap,self.ops12,w,h):
            self.derniere_relance13b=t
            self.etat_semantique="UNKNOWN"
            self.statistiques["relances_menu14b"]+=1
            self.menu14b.enregistrer(plan,point,self.precedent_visuel,t)
            return action
        return None
