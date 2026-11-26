"""Acteur VLM temps réel avec coaching indépendant sur le même serveur."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler

from PIL import Image, ImageChops, ImageDraw, ImageStat

from agent.phase10 import (AgentPhase10, capacites_vlm10, compact_brief10,
                          compiler_macro10, macro_active10, miniature_diff10)
from agent.protocole import Action


ACTEUR11 = (
    'Play the visible NOW screen using the goal and legal controls. Output only one JSON object '
    'whose plan is an array of strings. Use exact listed keys, join simultaneous keys with +, '
    'and repeat a key to keep it held. Wait only for a specific visible reason. '
    'While playing, prefer sustained useful movement or interaction. '
    'At a menu, target the visible button or use the brief’s start key. If stalled, vary the action.'
)
COACH11 = (
    "Use the four ordered game images and the public brief. Determine the current visible state and "
    "a short transferable tactic. Output four short lines: STATE: MENU|PLAYING|GAME_OVER, "
    "GOAL:, STRATEGY:, AVOID:. Do not send commands. Stay within 60 tokens."
)
ETATS11 = {"MENU","PLAYING","GAME_OVER"}
REDÉMARRAGE11 = re.compile(r"\b(?:restart|start|resume|retry|play again|reset|"
                            r"démarrer|recommencer|relancer)\b", re.I)
POINTEUR11 = re.compile(
    r"([mclrd])\s*([0-9]{1,3})(?:\s*,\s*|\s+)([0-9]{1,3})(?:\s*@\s*([1-4]))?", re.I)


def lire_macro11(texte):
    if type(texte) is not str:
        return None
    texte = texte[:1600]
    debut = next((i for i, c in enumerate(texte) if c in "{["), None)
    if debut is None:
        return None
    try:
        valeur, _ = json.JSONDecoder().raw_decode(texte, debut)
    except (ValueError, RecursionError):
        return None
    if type(valeur) is dict and set(valeur) == {"plan"}:
        valeur = valeur["plan"]
    return valeur if type(valeur) is list and 1 <= len(valeur) <= 8 and all(
        type(x) is str and 0 < len(x) < 24 for x in valeur) else None


def lire_intentions11(texte, slots, *, fusion_clic=False):
    plan = lire_macro11(texte)
    if plan is None or len(plan) > 3:
        return None
    intentions = []
    for action in plan:
        if m := POINTEUR11.fullmatch(action.strip()):
            op, x, y, duree = m.groups()
            op = op.lower()
            if fusion_clic and op in "clr" and not duree and intentions and intentions[-1] == f"m{x},{y}":
                # Le clic positionne déjà le pointeur. Un survol temporisé reste explicite.
                intentions.pop()
            action = f"{op}{x},{y}" + (f"@{duree}" if duree else "")
        intentions.append(action)
    taille, supplement = divmod(slots, len(intentions))
    return [action for i, action in enumerate(intentions) for _ in range(taille + (i < supplement))]


def lire_coach11(texte):
    champs = {}
    for ligne in str(texte)[:380].splitlines():
        nom, delim, valeur = ligne.partition(":")
        if delim and (nom := nom.strip().upper()) in {"STATE","GOAL","STRATEGY","AVOID"}:
            champs[nom] = compact_brief10(valeur,100)
    if champs.get("STATE") not in ETATS11:
        return None
    return champs["STATE"], " | ".join(f"{nom}: {champs[nom]}" for nom in
         ("STATE","GOAL","STRATEGY","AVOID") if champs.get(nom))[:320]


class ClientQwen11:
    def __init__(self, endpoint="http://127.0.0.1:19010"):
        url=urlsplit(endpoint)
        if (url.scheme!="http" or url.hostname not in {"127.0.0.1","::1"} or
                url.username or url.query or url.fragment):
            raise ValueError("Le serveur VLM doit rester sur la boucle locale.")
        self.url=endpoint.rstrip("/")+"/v1/chat/completions"
        self.opener=build_opener(ProxyHandler({}))

    def __call__(self, image, texte, *, coach=False):
        mem=io.BytesIO()
        image.save(mem,format="JPEG",quality=80)
        messages=[{"role":"system","content":COACH11 if coach else ACTEUR11},
                  {"role":"user","content":[{"type":"text","text":texte},
                   {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"
                    +base64.b64encode(mem.getvalue()).decode("ascii")}}]}]
        data={"model":"phase11-qwen","messages":messages,"temperature":0,"max_tokens":60 if coach else 80,
              "chat_template_kwargs":{"enable_thinking":False}}
        requete=Request(self.url,data=json.dumps(data).encode(),
                         headers={"Content-Type":"application/json"})
        with self.opener.open(requete,timeout=4 if not coach else 8) as rep:
            v=json.load(rep)
        usage=v.get("usage") or {}
        cache=usage.get("prompt_tokens_details") or {}
        return v["choices"][0]["message"].get("content") or "", int(cache.get("cached_tokens",0) or 0)


def _img11(jpeg, taille):
    with Image.open(io.BytesIO(jpeg)) as f:
        return f.convert("RGB").resize(taille,Image.Resampling.BILINEAR)


def vision_acteur11(jpeg, precedent, souris, curseur, largeur, hauteur):
    taille=(576, max(128,min(480,round(576*hauteur/max(1,largeur)))))
    image=_img11(jpeg,taille)
    if precedent:
        ancien=_img11(precedent,taille)
        diff=ImageChops.difference(image,ancien).convert("L")
        accent=diff.point(lambda n: min(54,max(0,n-14)*2))
        image.paste((255,212,80),mask=accent)
    if souris:
        grille=Image.new("RGBA",taille)
        d=ImageDraw.Draw(grille)
        w,h=taille
        for i in range(5):
            x,y=round(i*(w-1)/4),round(i*(h-1)/4)
            d.line((x,0,x,h-1),fill=(246,248,255,67))
            d.line((0,y,w-1,y),fill=(246,248,255,67))
            s=str(min(999,250*i))
            d.text((min(x,w-21),0),s,fill="white",stroke_width=1,stroke_fill="black")
            d.text((0,min(y,h-12)),s,fill="white",stroke_width=1,stroke_fill="black")
        if curseur is not None:
            x=round(min(1,max(0,curseur[0]/max(1,largeur-1)))*(w-1))
            y=round(min(1,max(0,curseur[1]/max(1,hauteur-1)))*(h-1))
            for marge,c in ((2,"black"),(0,"white")):
                d.line((x-9,y,x+9,y),fill=c,width=1+2*marge)
                d.line((x,y-9,x,y+9),fill=c,width=1+2*marge)
                d.ellipse((x-5,y-5,x+5,y+5),outline=c,width=1+marge)
        image.paste(grille,mask=grille.getchannel("A"))
    return image


def vision_coach11(frames):
    planche=Image.new("RGB",(576,380),(8,11,15))
    d=ImageDraw.Draw(planche)
    for i, jpeg in enumerate(frames[-4:]):
        x,y=288*(i%2),190*(i//2)
        planche.paste(_img11(jpeg,(288,172)),(x,y+18))
        d.text((x+5,y+2),str(i+1),fill="white")
    return planche


def _profil11(touches, controles, description):
    parties=re.split(r"[;\n.]", controles+"\n"+description)
    relances=[]
    for segment in parties:
        if REDÉMARRAGE11.search(segment):
            for cle, mots in (("Enter",r"\benter\b|\breturn\b"),("Space",r"\bspace(?:bar)?\b|\bespace\b"),
                              ("r",r"(?<!\w)r(?!\w)|\bkeyr\b")):
                if cle in touches and re.search(mots,segment,re.I) and cle not in relances:
                    relances.append(cle)
    return relances


def _curseur11(valeur):
    if isinstance(valeur,dict):
        valeur=(valeur.get("x"),valeur.get("y"))
    if isinstance(valeur,(tuple,list)) and len(valeur)==2 and all(
            type(x) in (int,float) and math.isfinite(x) for x in valeur):
        return tuple(valeur)
    return None


class AgentPhase11(AgentPhase10):
    def __init__(self, backend=None):
        mode=os.environ.get("GGA_PHASE11_BACKEND")
        if backend is None and mode=="sglang":
            backend=ClientQwen11()
        if backend is None and mode=="relais":
            def backend(image, texte, *, coach=False):
                if coach:
                    return "STATE: PLAYING\nGOAL: follow the brief\nSTRATEGY: explore",0
                return '{"plan":["A","A","A","A","A"]}',0
        super().__init__(backend,age_max=1.85)
        self.coach_pool=ThreadPoolExecutor(max_workers=1) if backend else None
        self.latences_coach_ms=deque(maxlen=1000)
        self.coach_venir=None
        self.reponses_valides=deque(maxlen=8)
        self.etat11()

    def etat11(self):
        self.frames11=deque(maxlen=8)
        self.frames_coach=deque(maxlen=4)
        self.derniere_frame_coach=-10.
        self.prochain_coach=-1.
        self.dernier_coach=-20.
        self.playbook=""
        self.etat_semantique="UNKNOWN"
        self.effets=defaultdict(list)
        self.calibration_debut=None
        self.dernier_effet=0.

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        if self.coach_venir and self.coach_venir[-1].cancel():
            self.coach_venir=None
        self.etat11()

    def _quantifier(self, image, obs, t):
        miniature=miniature_diff10(image)
        delta=None
        if miniature is not None and self.precedent_visuel is not None:
            delta=ImageChops.difference(miniature,self.precedent_visuel)
            diff=ImageStat.Stat(delta).mean[0]/255.
        else:
            diff=0.
        self.precedent_visuel=miniature
        self.immo=self.immo+1 if diff<.004 else 0
        self.dernier_effet=.65*self.dernier_effet+.35*diff
        if diff>=.020:
            self.degagements=0
            if self.reprise_attendue:
                self.statistiques["changement_apres_unstick"]+=1
                self.reprise_attendue=False
        if delta is None:
            return
        cle=tuple((obs.held or {}).get("keys") or ())
        if cle:
            self.memoire.append(f"{'+'.join(cle)[:42]}>{100*diff:.1f}%")
        if self.calibration_debut is None and cle and (diff>=.004 or self.etat_semantique=="PLAYING"):
            self.calibration_debut=t
        if not cle or self.calibration_debut is None or t-self.calibration_debut>2.8:
            return
        # L'effet est une corrélation observée, y compris si le décor défile.
        valeurs=list(delta.getdata())
        poids=[max(0,v-18) for v in valeurs]
        total=sum(poids)
        if total and len(cle)==1 and len(self.effets[cle[0]])<8:
            x=round(999*sum((i%64)*v for i,v in enumerate(poids))/(63*total))
            y=round(999*sum((i//64)*v for i,v in enumerate(poids))/(39*total))
            self.effets[cle[0]].append((x,y,100*diff))
            self.statistiques["transitions_calibration"]+=1

    def _lancer(self, jauge, texte, *, coach=False):
        origine=perf_counter()
        image=vision_coach11(jauge) if coach else vision_acteur11(*jauge)
        retour, cache=self.vlm(image,texte,coach=coach)
        return retour, cache, 1000*(perf_counter()-origine)

    def _lecture_coach(self, t, maintenant, description, controles):
        if self.coach_venir:
            partie, origine, futur=self.coach_venir
            if not futur.done():
                return
            self.coach_venir=None
            try:
                texte, cache, ms=futur.result()
                self.latences_coach_ms.append(ms)
                self.statistiques["coach_reponses"]+=1
                self.statistiques["coach_tokens_cache"]+=cache
                if partie==self.index_partie and maintenant-origine<=9 and (info:=lire_coach11(texte)):
                    self.etat_semantique,self.playbook=info
                    self.statistiques["coach_appliques"]+=1
                else:
                    self.statistiques["coach_ecartes"]+=1
            except (OSError,ValueError,TypeError,RuntimeError,KeyError,IndexError):
                self.statistiques["coach_erreurs"]+=1
        if self.coach_pool is not None and self.a_venir is None and self.frames_coach and (t>=self.prochain_coach or (
                self.immo>=5 and t-self.dernier_coach>=3.5)):
            contexte=f"Goal {compact_brief10(description,600)}\nControls {compact_brief10(controles,480)}"
            self.coach_venir=(self.index_partie,maintenant,self.coach_pool.submit(
                 self._lancer,tuple(self.frames_coach),contexte,coach=True))
            self.dernier_coach=t
            self.prochain_coach=t+9.
            self.statistiques["coach_demandes"]+=1

    def _texte_acteur(self, description, controles, cap, rapide):
        noms=", ".join(cap.cles.values()) or "none"
        souris=", ".join(sorted(cap.souris)) or "none"
        preuves=[]
        for cle, points in self.effets.items():
            if len(points)>=2:
                x,y,v=(median(c) for c in zip(*points))
                preuves.append(f"{cle} near {int(x)},{int(y)} Δ{v:.1f}%")
        horizon="Return exactly 4 slots of 100 ms" if rapide else "Return exactly 5 slots of 200 ms"
        if cap.souris:
            horizon = (
                "Return 1 to 3 ordered intents, repeated by the controller over the next macro. "
                "A pointer intent has a prefix then integer X,Y on the image grid from 0 to 999. "
                "Prefixes: m move, c left click, r right click, d drag. Use only allowed controls. "
                "Choose coordinates from the depicted target. Keep the answer short and close the JSON."
            )
        return (f"Goal: {compact_brief10(description,480)}. Controls: {compact_brief10(controles,460)}.\n"
                f"Legal keys: {noms}. Pointer operations: {souris}. {horizon}.\n"
                f"VERIFIED_CONTROLS (visual correlation): {'; '.join(preuves[:8]) or 'no repeated evidence yet'}.\n"
                f"Recent: {' | '.join(list(self.memoire)[-4:]) or 'new game'}.\n"
                f"Playbook: {self.playbook or 'inspect NOW and act'}. "
                +("STUCK, vary the action or choose a visible restart." if self.immo>=3 else ""))

    def _degager11(self, t, w, h, cap, controles, description):
        if self.immo<3 or t-self.dernier_degagement<3.5:
            return None
        choix=_profil11(cap.cles.values(),controles,description)
        if cap.clic_demarrage and "click" in cap.souris:
            choix.append("clique")
        if not choix:
            return None
        cle=choix[self.degagements%len(choix)]
        if cle=="clique":
            action=Action("click",{"x":w//2,"y":h//2,"button":"left"},{"phase":"unstick11"})
        elif "sequence" in cap.outils:
            action=Action("sequence",{"steps":[{"keys":[cle],"duration_ms":120},
                          {"keys":[],"duration_ms":0}]},{"phase":"unstick11"})
        else:
            action=cap.profil.action((cle,),cap.outils,duree=120,phase="unstick11")
        if action and cap.verifier(action,w,h):
            self.dernier_degagement=t
            self.degagements+=1
            self.reprise_attendue=True
            self.statistiques["unstick"]+=1
            return action
        return None

    def _traiter_acteur(self, obs, t, maintenant, cap, w, h, controles):
        if self.a_venir is None or not self.a_venir[-1].done():
            return
        partie, origine_t, origine, rapide, futur=self.a_venir
        self.a_venir=None
        try:
            texte, cache, ms=futur.result()
            self.latences_inference_ms.append(ms)
            self.statistiques["reponses"]+=1
            self.statistiques["acteur_tokens_cache"]+=cache
            age=max(t-origine_t,maintenant-origine)
            self.ages_ms.append(1000*age)
            if partie!=self.index_partie or age>self.age_max:
                self.statistiques["conseils_perimes"]+=1
                return
            lire = lire_macro11
            if cap.souris:
                def lire(entree):
                    return lire_intentions11(entree, 4 if rapide else 5, fusion_clic={"move","click"} <= cap.souris)
            action,strict=compiler_macro10(texte,cap,w,h,controles,lire=lire,
                        duree_defaut=2 if rapide else 4, minimum=400 if rapide else 900,
                        maximum=600 if rapide else 1200,max_pas=6,clic_ms=160 if cap.souris else 35)
            self.statistiques["macros_strictes"]+=strict
            if strict:
                self.reponses_valides.append(texte[:180])
            if action and action.tool=="sequence":
                self.statistiques["macros_compilees"]+=1
                if macro_active10(action):
                    self.macro_prete=(action,origine_t,origine)
            elif action:
                self.macro_prete=(action,origine_t,origine)
            if not strict:
                self.reponses_invalides.append(str(texte)[:180])
        except (OSError,ValueError,TypeError,RuntimeError,KeyError,IndexError) as e:
            self.statistiques["erreurs_inference"]+=1
            self.erreurs_vlm.append(f"{type(e).__name__} {e}"[:240])

    def _step10(self, obs, tools, maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour+=1
        self.dernier_temps=t=float(obs.elapsed_s)
        w,h=int(obs.info.get("width",1600)),int(obs.info.get("height",1000))
        description,controles=str(obs.info.get("description","")),str(obs.info.get("controls",""))
        if self.cap is None:
            self.cap=capacites_vlm10(controles,description,tools)
        cap=self.cap
        reste=max(0.,float(obs.program_left_s))
        held=obs.held or {}
        self.statistiques["decisions"]+=1
        self.statistiques["captures_entrees_maintenues"]+=bool(held.get("keys") or held.get("buttons"))
        if self.derniere_action10 is not None and self.derniere_action10.meta.get("phase")=="vlm11":
            self.statistiques["macros_accusees"]+=obs.last_action.get("ok") is True
            self.statistiques["refus"]+=obs.last_action.get("ok") is False
        image=obs.image
        precedent=None
        if image:
            if self.frames11:
                precedent=min(self.frames11,key=lambda f:abs(t-.20-f[0]))[1]
            self.frames11.append((t,image))
            if t-self.derniere_frame_coach>=.45:
                self.frames_coach.append(image)
                self.derniere_frame_coach=t
        self._quantifier(image,obs,t)
        self._traiter_acteur(obs,t,maintenant,cap,w,h,controles)
        if self.macro_prete:
            action,origine_t,origine=self.macro_prete
            age=max(t-origine_t,maintenant-origine)
            if age>self.age_max:
                self.statistiques["macros_expirees_en_file"]+=1
                self.macro_prete=None
            elif reste<=.22:
                self.ages_application_ms.append(1000*age)
                self.macro_prete=None
                self.statistiques["macros_emises"]+=action.tool=="sequence"
                self._lecture_coach(t,maintenant,description,controles)
                return self._commander10(Action(action.tool,action.params,{"phase":"vlm11"}))
        p50=median(list(self.latences_inference_ms)[-24:])/1000 if self.latences_inference_ms else .4
        if (self.a_venir is None and self.macro_prete is None and self.executant is not None
                and image and reste<=p50+.12):
            rapide=self.dernier_effet>=.032 and self.etat_semantique not in {"MENU","GAME_OVER"}
            forme=(image,precedent,cap.souris,_curseur11(held.get("pointer")),w,h)
            futur=self.executant.submit(self._lancer,forme,
                        self._texte_acteur(description,controles,cap,rapide))
            self.a_venir=(self.index_partie,t,maintenant,rapide,futur)
            self.statistiques["demandes"]+=1
            self.statistiques["demandes_horizon_court"]+=rapide
        self._lecture_coach(t,maintenant,description,controles)
        if reste<=.05 and (action:=self._degager11(t,w,h,cap,controles,description)):
            return self._commander10(action)
        if "skip" in cap.outils:
            return self._commander10(Action("skip",{},{"phase":"continuite11" if reste else "attente11"}))
        if "wait" in cap.outils:
            return self._commander10(Action("wait",{"duration_ms":60},{"phase":"attente11"}))
        return self._commander10(Action("skip",{}))

    def fermer11(self):
        for executor in (self.executant,self.coach_pool):
            if executor is not None:
                executor.shutdown(wait=True,cancel_futures=True)
