"""Causal AutoPILOT and compact pointer actions for the Phase 15B agent."""
from __future__ import annotations

import io
import re
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from gga.protocol import validate

from agent.autopilot15 import (
    DIRECTIONS15, Controle15, EtatPilotage15, assainir15, causaliser15, clusters15,
    compiler15, delta15, direction_commande15, geometrie15, pixels15, reparer15, verifier_replay15,
)
from agent.phase13b import vision13b
from agent.phase14 import schema_plan_dabord14
from agent.phase14b import AgentPhase14B, scene_riche14b, tracer14b
from agent.phase15a import AgentAutoPilot15, Architecte15
from agent.protocole import Action


POINT15B = r"[0-9]{2},[0-9]{2}"
POINTS_CANONIQUES15B = re.compile(r"(?<!\d)(\d{1,3}),(\d{1,3})(?!\d)")
POINTS_COURTS15B = re.compile(rf"(?<!\d)({POINT15B})(?!\d)")
CAPTURE15B = 18.


def syntaxe15b(cap, ops):
    simples = [re.escape(k) for k in cap.cles.values() if "+" not in k and k not in {"wait","continue"}]
    formes = [re.escape(k) for k in cap.cles.values() if k.count("+")==1]
    pointeurs = [rf"{op}{POINT15B}" if op!="d" else rf"d{POINT15B}>{POINT15B}" for op in ops]
    formes.extend(pointeurs)
    if simples:
        touche = "(?:"+"|".join(simples)+")"
        cles = rf"{touche}(?:\+{touche})?"
        formes.append(cles)
        if pointeurs:
            formes.append(rf"{cles}\+(?:{'|'.join(pointeurs)})")
    return "^(?:"+"|".join(formes or ["wait"])+")$"


def schema15b(cap, ops):
    schema = schema_plan_dabord14(cap,ops)
    proprietes = schema["json_schema"]["schema"]["properties"]
    p = proprietes["plan"]["anyOf"]
    motif = syntaxe15b(cap,ops)
    p[0]["items"]["anyOf"][0]["pattern"] = motif
    p[1]["items"]["pattern"] = motif
    proprietes["see"]["maxLength"] = 32
    return schema


def raccourcir15b(texte):
    return POINTS_CANONIQUES15B.sub(lambda p:f"{min(99,int(p[1])//10):02},{min(99,int(p[2])//10):02}",texte)


def agrandir15b(texte):
    return POINTS_COURTS15B.sub(lambda m: ",".join(str(int(v)*10+5) for v in m[1].split(",")),texte)


def vision15b(jpeg, souris, pointeur, viewport):
    if not souris:
        return vision13b(jpeg,False,pointeur,viewport)
    with Image.open(io.BytesIO(jpeg)) as src:
        image=src.convert("RGB")
    image.thumbnail((640,640),Image.Resampling.LANCZOS)
    w,h=image.size
    d=ImageDraw.Draw(image,"RGBA")
    for i in range(10):
        x,y=int(i*w/10),int(i*h/10)
        d.line((x,0,x,h),fill=(245,245,245,55))
        d.line((0,y,w,y),fill=(245,245,245,55))
        d.text((x+2,2),f"{10*i:02}",fill=(255,255,255,195),stroke_width=1,stroke_fill=(0,0,0,180))
        d.text((2,y+2),f"{10*i:02}",fill=(255,255,255,195),stroke_width=1,stroke_fill=(0,0,0,180))
    if pointeur:
        x,y=pointeur[0]*w/max(1,viewport[0]),pointeur[1]*h/max(1,viewport[1])
        d.line((x-5,y,x+5,y),fill=(255,255,255,205))
        d.line((x,y-5,x,y+5),fill=(255,255,255,205))
    return image


class Capture15B:
    def __init__(self):
        self.observations = deque(maxlen=96)

    def ajouter(self,t,jpeg,direction):
        self.observations.append((t,jpeg,direction))

    def preparer(self):
        nombre=len(self.observations)
        if nombre<10:
            return None
        obs=tuple(self.observations)
        indices=tuple(np.linspace(0,nombre-1,10,dtype=int))
        apprentissage=(indices[2],indices[4],indices[6])
        reserves=tuple(i for i in indices if i not in apprentissage)
        selection=set(reserves)
        paires=[(i-1,d,i) for i,(t,_,d) in enumerate(obs) if i>0 and i not in selection
                and i-1 not in selection and .15 <= t-obs[i-1][0] <= .55]
        return (tuple(obs[i][1] for i in apprentissage),tuple(obs[i][1] for i in reserves),
                tuple(x[1] for x in obs),tuple(paires))


def synthese15b(expert, ajustement, reserve, chronologie, paires, cap, ops, taille, brief):
    debut=perf_counter()
    frames=tuple(pixels15(p,224) for p in ajustement)
    garde=tuple(pixels15(p,224) for p in reserve)
    # Keep the sample bounded and separate from the seven dry-run frames.
    actifs=[p for p in paires if p[1] is not None][-26:]
    repos=[p for p in paires if p[1] is None][-10:]
    paires=tuple(sorted(actifs+repos))
    indices=tuple(dict.fromkeys(i for a,_,b in paires for i in (a,b)))
    remap={i:n for n,i in enumerate(indices)}
    images=tuple(pixels15(chronologie[i],224) for i in indices) or frames
    transitions=tuple((remap[a],d,remap[b]) for a,d,b in paires)
    clusters=causaliser15(clusters15(frames),images,transitions)
    dinamique=[(d is not None,delta15(images[a],images[b])) for a,d,b in transitions]
    geom=geometrie15(tuple(pixels15(j,288,Image.Resampling.BILINEAR) for j in ajustement),
                     dinamique,frames[0].shape[:2])
    if not clusters:
        return None, clusters, geom, [{"valide":False,"diagnostic":"Aucun cluster"}],0.
    proposer=expert.preparer(ajustement,clusters,cap,ops,brief,geom)
    w,h=taille

    def verifier(p):
        p2=assainir15(p,clusters,garde,geom)
        mesure=verifier_replay15(p2,clusters,garde,geom,
                                lambda p,plan:compiler15(p,plan,cap,ops,w,h),
                                lambda a:validate(a.tool,a.params,w,h),causal=True)
        mesure["murs_exclus"]=sorted(set(p.wall_ids)-set(p2.wall_ids))
        return mesure

    programme,preuves=reparer15(proposer,verifier,clusters,tuple(cap.cles.values()),ops)
    if programme:
        programme=assainir15(programme,clusters,garde,geom)
    return programme,clusters,geom,preuves,1000*(perf_counter()-debut)


def traiter15b(controle,jpeg,avant,t,semantique,confirmation,cap,ops,taille):
    debut=perf_counter()
    image=pixels15(jpeg,224)
    delta=delta15(avant,image) if avant is not None else 0.
    controle.etat.avance_confirmee=confirmation
    plan,raison,_=controle.tick(image,t,delta,semantique)
    if raison or not plan:
        return None,raison,image,1000*(perf_counter()-debut)
    if controle.programme.mode=="grid_bfs" and controle.etat.depart is not None:
        # Execute one intervention at a time when learning blocked edges.
        a=controle.etat.depart
        if plan[0] in controle.programme.move_keys:
            k=controle.programme.move_keys.index(plan[0])
            dx,dy=DIRECTIONS15[k]
            controle.etat.attente=(a,(a[0]+dx,a[1]+dy))
        plan=plan[:1]
    action=compiler15(controle.programme,plan,cap,ops,*taille)
    return action,raison,image,1000*(perf_counter()-debut)


class AgentPhase15B(AgentAutoPilot15):
    construire_schema13b = staticmethod(schema15b)
    prompt_acteur13b = (AgentPhase14B.prompt_acteur13b +
        " Return plan first. Keep see to at most four words. Pointer coordinates use exactly "
        "two digits per axis 00..99. Combine at most two keys with one pointer operation.")

    def __init__(self,*args,**kwargs):
        self.vision_pool15b=ThreadPoolExecutor(max_workers=1,thread_name_prefix="capture15b")
        super().__init__(*args,**kwargs)

    def etat13b(self):
        super().etat13b()
        self.collecte15b=Capture15B()
        self.futur_capture15b=None
        self.futur_tick15b=None
        self.derniere_vue15b=None
        self.limite_capture15b=CAPTURE15B
        self.resyntheses15b=0
        self.signal_relance15b=False
        self.dernier_auto15b=False
        self.ack_auto15b=False

    def fermer11(self):
        self.vision_pool15b.shutdown(wait=False,cancel_futures=True)
        super().fermer11()

    def _init13b(self,obs,tools):
        super()._init13b(obs,tools)
        self.grammaire13b=re.compile(syntaxe15b(self.cap,self.ops12))
        for nom in ("systeme12","systeme_coach13b"):
            value=getattr(self,nom)
            setattr(self,nom,raccourcir15b(value).replace("grid 0..999","grid 00..99"))

    def _compiler_plan_acteur13b(self,plan,w,h,held):
        return super()._compiler_plan_acteur13b([agrandir15b(i) for i in plan],w,h,held)

    def _prompts13b(self,obs):
        stable,dyn=super()._prompts13b(obs)
        return stable,raccourcir15b(dyn)

    def _soumettre_acteur13b(self,*args):
        if not hasattr(self.vlm,"opener"):
            return self.executant.submit(self._vision_acteur13b,*args)
        signal=Future()
        cadres=tuple(self.frames14b)
        metriques=self.trail_ms14

        def rendu(jpeg,souris,pointeur,viewport):
            image=vision15b(jpeg,souris,pointeur,viewport)
            debut=perf_counter()
            if len(cadres)==3 and (souris or scene_riche14b(image)):
                tracer14b(image,cadres)
            metriques.append(1000*(perf_counter()-debut))
            return image

        self.executant.submit(self._lire_flux14,signal,self.sse14,*args,rendu=rendu)
        return signal

    def _receiver15b(self,t):
        if self.futur15 is None or not self.futur15.done():
            return
        try:
            p,c,g,preuves,ms=self.futur15.result()
            self.resultats15=preuves
            self.statistiques["architecte_ms15"]=ms
            if p:
                self.controle15=Controle15(p,c,g,t,t,etat=EtatPilotage15(causal=True))
                self.a_venir=None
                self.macro_prete=None
                self.statistiques["architecte_valide15"]+=1
        except (OSError,ValueError,TypeError) as exc:
            self.resultats15=[{"valide":False,"diagnostic":str(exc)}]
        self.futur15=None

    def _capturer15b(self,obs,t,taille):
        if self.deja_propose15 or self.cap is None:
            return
        if self.futur_capture15b is not None and not self.futur_capture15b.done():
            return
        if t<self.limite_capture15b:
            held=obs.held or {}
            direction=direction_commande15(held.get("keys") or ())
            self.futur_capture15b=self.vision_pool15b.submit(self.collecte15b.ajouter,t,obs.image,direction)
            return
        self.deja_propose15=True
        cap,ops=self.cap,dict(self.ops12)
        brief=f"{obs.info.get('description','')}\n{obs.info.get('controls','')}"
        collecte=self.collecte15b

        def calcul():
            e=collecte.preparer()
            if e is None:
                return None,(),None,[{"valide":False,"diagnostic":"Moins de dix captures"}],0.
            return synthese15b(self.architecte15,*e,cap,ops,taille,brief)

        self.futur15=self.pool15.submit(calcul)

    def _activer15b(self,obs,t,taille,maintenant):
        if self.controle15 is None:
            return None
        self._recevoir_coach12(maintenant)
        accus=obs.last_action or {}
        if self.dernier_auto15b and accus.get("tool")=="sequence":
            self.ack_auto15b=accus.get("ok") is True
        if self.controle15.programme.mode=="grid_bfs" and self.dernier_auto15b and obs.program_left_s>.05:
            return Action("skip",{},{"phase":"autopilot15grille_en_cours"})
        action=None
        if self.futur_tick15b:
            ancien,futur=self.futur_tick15b
            if not futur.done():
                return Action("skip",{},{"phase":"autopilot15attente_cpu"}) if self.dernier_auto15b else None
            self.futur_tick15b=None
            try:
                action,raison,self.derniere_vue15b,ms=futur.result()
                self.latences15.append(ms)
                if action is not None:
                    validate(action.tool,action.params,*taille)
            except (ValueError,TypeError):
                action,raison=None,"contrat_sdk"
            if raison:
                self.raison15.append(raison)
                self.controle15=None
                self.programme_fin13b=0.
                self.dernier_auto15b=False
                self.signal_relance15b=self.resyntheses15b==0
                return None
            if t-ancien>.42:
                self.controle15.etat.attente=None
                action=None
        # The observation at the next step contains the effect of the last applied tap.
        if action is None or self.controle15.programme.mode!="grid_bfs":
            self.futur_tick15b=(t,self.vision_pool15b.submit(traiter15b,self.controle15,obs.image,
                self.derniere_vue15b,t,self.etat_semantique,self.ack_auto15b,self.cap,self.ops12,taille))
            self.ack_auto15b=False
        self.dernier_auto15b=action is not None
        return action

    def _step10(self,obs,tools,maintenant):
        t=float(obs.elapsed_s)
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
            self.dernier_temps=t
        taille=(int(obs.info.get("width",1600)),int(obs.info.get("height",1000)))
        if obs.image:
            if (self.signal_relance15b and self.menu14b.mouvements
                    and self.menu14b.mouvements[-1]>.25 and CAPTURE15B<float(obs.info.get("remaining_s",0))):
                self.collecte15b=Capture15B()
                self.limite_capture15b=t+CAPTURE15B
                self.deja_propose15=False
                self.signal_relance15b=False
                self.resyntheses15b+=1
            self._capturer15b(obs,t,taille)
            self._receiver15b(t)
            action=self._activer15b(obs,t,taille,maintenant)
            if action is not None:
                self.statistiques["decisions"]+=1
                self.statistiques["autopilot_decisions15"]+=action.tool!="skip"
                self.tour+=1
                self.dernier_temps=t
                return self._commander10(action)
        return AgentPhase14B._step10(self,obs,tools,maintenant)


Agent=AgentPhase15B
