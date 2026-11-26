"""Experimental streaming and temporal rendering. Policies use RGB, brief and public actions only."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import deque
from concurrent.futures import Future, InvalidStateError
from time import perf_counter
from urllib.request import Request

import numpy as np
from PIL import Image, ImageDraw

from agent.phase13b import vision13b
from agent.phase13c import ACTEUR13C, AgentPhase13C, lire_plan13c, schema13c


PLAN_D_ABORD14=re.compile(r'^\s*\{\s*"plan"\s*:\s*')
DECODEUR14=json.JSONDecoder()


def plan_partiel14(texte):
    debut=PLAN_D_ABORD14.match(texte)
    if debut is None:
        return None
    try:
        plan,_=DECODEUR14.raw_decode(texte,debut.end())
    except ValueError:
        return None
    if isinstance(plan,list) and 1<=len(plan)<=4 and all(isinstance(p,str) for p in plan):
        return plan
    return None


def evenements_sse14(lignes):
    donnees=[]
    for ligne in lignes:
        ligne=ligne.decode("utf8") if isinstance(ligne,bytes) else ligne
        ligne=ligne.rstrip("\r\n")
        if not ligne:
            if donnees:
                data="\n".join(donnees)
                if data=="[DONE]":
                    return
                yield json.loads(data)
                donnees.clear()
        elif ligne.startswith("data:"):
            donnees.append(ligne[5:].removeprefix(" "))
    if donnees and donnees!=["[DONE]"]:
        yield json.loads("\n".join(donnees))


def schema_plan_dabord14(cap,ops):
    schema=schema13c(cap,ops)
    objet=schema["json_schema"]["schema"]
    p=objet["properties"]
    objet["properties"]={nom:p[nom] for nom in ("plan","see")}
    objet["required"]=["plan","see"]
    return schema


class AgentSSE14(AgentPhase13C):
    prompt_acteur13b=ACTEUR13C.replace('{"see":"avatar near left edge","plan":["KEY"]}',
                                     '{"plan":["KEY"],"see":"avatar near left edge"}')
    construire_schema13b=staticmethod(schema_plan_dabord14)

    def etat13b(self):
        super().etat13b()
        self.sse14=deque(maxlen=240)

    def _acteur_disponible13b(self):
        return not self.a_venir and (not self.coach_venir or os.environ.get("GGA_PHASE14_COACH_PARALLEL")=="1")

    def _soumettre_acteur13b(self,*args):
        signal=Future()
        self.statistiques["sse_lance_pendant_coach14"]+=self.coach_venir is not None
        self.executant.submit(self._lire_flux14,signal,self.sse14,*args)
        return signal

    def _lire_flux14(self, signal, mesures, jpeg, pointeur, viewport, souris, dyn, stable, systeme, schema, *, rendu=None):
        t0=perf_counter()
        texte,fin,ttft,depart,plan_early="",None,None,None,None
        cache,tokens=0,0

        def repondre(valeur):
            try:
                signal.set_result(valeur)
            except InvalidStateError:
                pass

        try:
            image=(rendu or vision13b)(jpeg,souris,pointeur,viewport)
            buf=io.BytesIO()
            image.save(buf,format="JPEG",quality=83)
            data={"model":"phase11-qwen","temperature":0,"max_tokens":96,
                  "chat_template_kwargs":{"enable_thinking":False},"stream":True,
                  "stream_options":{"include_usage":True},"response_format":schema,
                  "messages":[{"role":"system","content":systeme},{"role":"user","content":[
                      {"type":"text","text":stable+"\n"+dyn},{"type":"image_url","image_url":{"url":
                          "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")}}]}]}
            req=Request(self.vlm.url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
            with self.vlm.opener.open(req,timeout=5) as flux:
                for evenement in evenements_sse14(flux):
                    if evenement.get("error"):
                        raise ValueError("Erreur du flux SGLang")
                    usage=evenement.get("usage") or {}
                    tokens=int(usage.get("prompt_tokens") or tokens)
                    cache=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or cache)
                    for choix in evenement.get("choices") or ():
                        fragment=(choix.get("delta") or {}).get("content") or ""
                        fin=choix.get("finish_reason") or fin
                        if fragment:
                            if ttft is None:
                                ttft=1000*(perf_counter()-t0)
                            texte+=fragment
                            if len(texte)>4096:
                                raise ValueError("Flux hors budget")
                            if depart is None and (plan_early:=plan_partiel14(texte)) is not None:
                                depart=1000*(perf_counter()-t0)
                                repondre((json.dumps({"plan":plan_early,"see":""}),0,0,"stop",depart))
            complet=1000*(perf_counter()-t0)
            if depart is None:
                repondre((texte,cache,tokens,fin,complet))
            see,plan=lire_plan13c(texte,fin)
            mesures.append({"premier_token_ms":ttft,"plan_ms":depart,"complet_ms":complet,"see":see,
                             "plan":plan or plan_early,"strict_complet":bool(plan),"finish":fin,
                             "tokens_cache":cache,"tokens_prompt":tokens})
        except Exception as exc:
            mesures.append({"plan_ms":depart,"complet_ms":1000*(perf_counter()-t0),
                             "erreur":type(exc).__name__,"strict_complet":False})
            if not signal.done():
                try:
                    signal.set_exception(exc)
                except InvalidStateError:
                    pass


def centres14(masque):
    h,w=masque.shape
    yy,xx=np.nonzero(masque)
    if len(xx)<8 or len(xx)>h*w*.28:
        return np.empty((0,2),dtype=float)
    tuile=8
    colonnes=(w+tuile-1)//tuile
    index=(yy//tuile)*colonnes+xx//tuile
    n=((h+tuile-1)//tuile)*colonnes
    compte=np.bincount(index,minlength=n)
    sx=np.bincount(index,weights=xx,minlength=n)
    sy=np.bincount(index,weights=yy,minlength=n)
    forts=np.flatnonzero(compte>=5)
    ordre=forts[np.argsort(-compte[forts],kind="stable")]
    gardes=[]
    for i in ordre:
        p=np.array([sx[i]/compte[i],sy[i]/compte[i]])
        if all(np.sum((p-q)**2)>=10**2 for q in gardes):
            gardes.append(p)
            if len(gardes)==6:
                break
    return np.asarray(gardes,dtype=float).reshape((-1,2))


def trajectoires14(frames):
    ancien,milieu,now=(f.astype(np.int16) for f in frames)
    def centres(a,b):
        return centres14(np.abs(b-a)>=23)
    p0,p1=centres(ancien,milieu),centres(milieu,now)
    couples=[]
    if len(p0) and len(p1):
        distances=np.sum((p0[:,None,:]-p1[None,:,:])**2,axis=2)
        for k in np.argsort(distances,axis=None):
            i,j=np.unravel_index(k,distances.shape)
            if distances[i,j]>23**2:
                break
            if all(i!=x and j!=y for x,y in couples):
                couples.append((i,j))
    return [(p0[i],p1[j]) for i,j in couples]


def trail_ttc14(image, historique, maintenant=None):
    if len(historique)<2:
        return image
    dim=(128,80)
    cadres=[]
    for jpeg in historique[-2:]+((maintenant,) if maintenant is not None else ()):
        with Image.open(io.BytesIO(jpeg)) as cadre:
            cadre.draft("L",dim)
            cadres.append(np.asarray(cadre.convert("L").resize(dim,Image.Resampling.BILINEAR)))
    if maintenant is None:
        cadres.append(np.asarray(image.convert("L").resize(dim,Image.Resampling.BILINEAR)))
    dessin=ImageDraw.Draw(image,"RGBA")
    facteur=np.asarray(image.size,dtype=float)/dim
    for start,now in trajectoires14(cadres):
        delta=now-start
        dist=float(np.linalg.norm(delta))
        if dist<.6:
            continue
        vect=delta*min(2.,16./dist)
        origine=tuple(np.round(start*facteur))
        actuel=tuple(np.round(now*facteur))
        cible=(now+vect)*facteur
        dessin.line([origine,actuel],fill=(80,203,255,130),width=1)
        dessin.line([actuel,tuple(cible)],fill=(255,191,65,175),width=1)
        perpendiculaire=np.array([-delta[1],delta[0]])/dist
        fleche=(now+vect-delta/dist*2.2)*facteur
        for sens in (-1,1):
            extremite=tuple(fleche+sens*perpendiculaire*1.25*facteur)
            dessin.line([extremite,tuple(cible)],fill=(255,191,65,175),width=1)
    return image


class AgentTrail14(AgentPhase13C):
    def etat13b(self):
        super().etat13b()
        self.frames14=deque(maxlen=3)
        self.trail_ms14=deque(maxlen=240)

    def _observer13b(self,obs,t):
        super()._observer13b(obs,t)
        if obs.image:
            self.frames14.append(obs.image)

    def _soumettre_acteur13b(self,*args):
        return self.executant.submit(self._trail_acteur14,tuple(self.frames14)[:-1],self.trail_ms14,*args)

    def _trail_acteur14(self, historique, mesures, jpeg, pointeur, viewport, souris, dyn, stable, systeme, schema):
        depart=perf_counter()
        image=vision13b(jpeg,souris,pointeur,viewport)
        rendu=perf_counter()
        trail_ttc14(image,historique,jpeg)
        mesures.append(1000*(perf_counter()-rendu))
        rep=self.vlm(image,dyn,systeme=systeme,stable=stable,schema=schema)
        return *rep,1000*(perf_counter()-depart)
