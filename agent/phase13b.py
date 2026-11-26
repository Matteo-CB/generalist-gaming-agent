"""Phase 12 actor with one clean frame, legal grammar and measured action feedback."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import deque
from dataclasses import replace
from statistics import median
from time import perf_counter
from urllib.request import Request

from PIL import Image, ImageDraw

from agent.phase10 import compact_brief10
from agent.phase11 import _curseur11, vision_coach11
from agent.phase12 import (AgentPhase12, ClientQwen12, ERREURS12, capacites_acteur12,
                           fraction_mouvement12, lire_plan12)
from agent.protocole import Action, grille_vers_pixels
from gga.protocol import MAX_KEYS, normalize_key, valid_key


HORIZON13B = 800
CLIC13B = 80
TAP13B = 100
RELACHE13B = 50
DELTA13B = .002
POINT13B = r"(?:[0-9]{1,3},[0-9]{1,3})"
MOUSE13B = re.compile(rf"([mcrh])({POINT13B})|d({POINT13B})>({POINT13B})")
GAME_OVER13B = re.compile(r"\b(?:game[ -]over|defeat|you lost|retry screen)\b", re.I)
KEY_START13B = re.compile(r"\bpress\s+['\"]?([\w-]+|any key)['\"]?\s+to\s+(?:begin|start|restart|resume)", re.I)
KEY_NAME13B = r"(?:Arrow(?:Up|Down|Left|Right)|Escape|Shift|Tab|Space|Enter|Control|Backspace|[A-Z0-9])"
KEY_LIST13B = re.compile(rf"\b(?:press|tap|hold|use)\s+({KEY_NAME13B}(?:\s*(?:,|/|\bor\b|\band\b)\s*{KEY_NAME13B})+)(?!\w)",re.I)
ACTEUR13B = (
    'Play this unfamiliar game toward the public goal. Return JSON {"see":"short position, goal or danger",'
    '"plan":["KEY"]}. Use NOW to locate the player, the next useful target and immediate danger. '
    'Use one intent to keep steering, firing or moving. Use two to four intents only for distinct taps '
    'or a concrete ordered sequence. Repeated keys in a multi-intent plan are re-tapped. '
    'Combine simultaneous input with +. Keep useful movement going across replies. '
    'Choose continue if the running input is still useful, wait only for a visible reason to release. '
    'Read LAST before repeating. If a direction is blocked or a click missed, choose a different '
    'direction, target or exact grid location. On a menu, act on the visible prompt or button.'
)
COACH13B = (
    "Review three chronological captures and the latest top/bottom HUD bands. Preserve the prior "
    "mechanics if supported by what happened. Use the visible objective, failed inputs and consequences "
    "to provide one practical tactic. Reply with STATE: MENU|PLAYING|GAME_OVER; then separate lines "
    "MECHANICS:, STRATEGY:, AVOID:. Avoid unsupported guesses and use short phrases."
)


def capacites13b(controles, description, outils):
    cap = capacites_acteur12(controles, description, outils)
    declarations = [t.parameters.get("properties", {}).get("key", {}).get("enum")
                    for t in outils if t.name in {"press_key", "key_down", "key_up"}]
    schema_ferme = declarations and all(d is not None for d in declarations)
    ajoutees=(normalize_key(n[0]) for liste in KEY_LIST13B.finditer(controles)
              for n in re.finditer(rf"(?<!\w){KEY_NAME13B}(?!\w)",liste[1],re.I))
    cles = tuple(dict.fromkeys((*cap.cles.values(),*(k for k in ajoutees if cap.profil.permet(k) and valid_key(k)))))
    if schema_ferme:
        autorisees = tuple(dict.fromkeys(k for groupe in declarations for k in groupe))
        cles = tuple(k for k in autorisees if valid_key(k) and cap.profil.permet(k))
    ops = {code: nom for code, outil, nom in (
        ("m","move","hover"),("c","click","left click"),("r","click","right click"),
        ("h","click","hold left"),("d","drag","drag from start to end")) if outil in cap.souris}
    return replace(cap, cles={k:k for k in cles}), ops


def syntaxe13b(cap, ops):
    cles = tuple(k for k in cap.cles.values() if k not in {"continue","wait"} and valid_key(k))
    souris = [f"{op}{POINT13B}" if op!="d" else f"d{POINT13B}>{POINT13B}" for op in ops]
    simples = [re.escape(k) for k in cles]
    comb = [re.escape(k) for k in cles if "+" not in k]
    formes = [p for k,p in zip(cles,simples) if "+" in k] + souris
    if comb:
        touche = "(?:"+"|".join(comb)+")"
        groupe = rf"{touche}(?:\+{touche}){{0,{MAX_KEYS-1}}}"
        formes.append(groupe)
        if souris:
            formes.append(rf"{groupe}\+(?:{'|'.join(souris)})")
    return "^(?:"+"|".join(formes or ["wait"])+")$"


def schema13b(cap, ops, *, voir_max=96):
    syntaxe = syntaxe13b(cap, ops)
    action = {"type":"string", "pattern":syntaxe}
    singleton = {"type":"array", "minItems":1, "maxItems":1,
                 "items":{"anyOf":[action, {"enum":["continue","wait"]}]}}
    ordre = {"type":"array", "minItems":2, "maxItems":4, "items":action}
    return {"type":"json_schema","json_schema":{"name":"plan_legal","strict":True,"schema":{
        "type":"object","additionalProperties":False,"required":["see","plan"],
        "properties":{"see":{"type":"string","maxLength":voir_max},"plan":{"anyOf":[singleton,ordre]}}}}}


def intention13b(texte, touches, ops):
    mots = [texte] if texte in touches else texte.split("+")
    cles, cible = [], None
    for mot in mots:
        if mot in touches and cible is None:
            if mot not in cles:
                cles.append(mot)
            continue
        p = MOUSE13B.fullmatch(mot)
        if not p or cible is not None:
            return None
        op, xy, depart, fin = p.groups()
        op = op or "d"
        if op not in ops:
            return None
        positions = tuple(tuple(map(int, a.split(","))) for a in (depart,fin) if a)
        cible = (op, positions or (tuple(map(int, xy.split(","))),))
    if len(cles)>MAX_KEYS or not (cles or cible):
        return None
    return cles,cible


def compiler13b(plan, cap, ops, w, h, held=(), *, tenir_final=False):
    if not plan or len(plan)>4:
        return None
    if plan==["continue"]:
        return cap.verifier(Action("skip",{},{"phase":"continue13b"}),w,h)
    if plan==["wait"]:
        return cap.verifier(Action("wait",{"duration_ms":HORIZON13B,"release_inputs":True},
                                   {"phase":"wait13b"}),w,h)
    intentions = [intention13b(p,cap.cles.values(),ops) for p in plan]
    if any(p is None for p in intentions):
        return None
    if "sequence" not in cap.outils:
        if len(intentions)==1 and not intentions[0][1]:
            a=cap.profil.action(tuple(intentions[0][0]),cap.outils,duree=HORIZON13B,phase="vlm13b")
            return cap.verifier(a,w,h) if a else None
        return None

    pas=[]
    unique=len(intentions)==1
    precedentes=set(held)

    def ajouter(cles,boutons,ms,position=None):
        xy = {"x":position[0],"y":position[1]} if position is not None else {}
        pas.append({"keys":cles,"buttons":boutons,"duration_ms":ms,**xy})

    for i,(cles,pointeur) in enumerate(intentions):
        if not unique and precedentes.intersection(cles):
            ajouter([],[],RELACHE13B)
        op, positions = pointeur or ("", (None,))
        xy=positions[0]
        tenue=cles if unique else []
        if op=="d":
            ajouter(cles,[],50,xy)
            ajouter(cles,["left"],80,xy)
            ajouter(cles,["left"],120,positions[1])
            ajouter(tenue,[],HORIZON13B-250 if unique else RELACHE13B,positions[1])
        elif op in {"c","r"}:
            ajouter(cles,[],50,xy)
            ajouter(cles,["right" if op=="r" else "left"],CLIC13B,xy)
            ajouter(tenue,[],HORIZON13B-130 if unique else RELACHE13B,xy)
        else:
            duree=HORIZON13B if unique else TAP13B
            if tenir_final and not unique and op=="h" and i==len(intentions)-1:
                duree=max(TAP13B,HORIZON13B-sum(p["duration_ms"] for p in pas))
            ajouter(cles,["left"] if op=="h" else [],duree,xy)
        precedentes=set(pas[-1]["keys"])
    if not unique and not (tenir_final and intentions[-1][1] and intentions[-1][1][0]=="h"):
        ajouter([],[],0)
    action=Action("sequence",grille_vers_pixels({"steps":pas},w,h),{"phase":"vlm13b"})
    return cap.verifier(action,w,h)


def vision13b(jpeg, souris=False, pointeur=None, viewport=None):
    with Image.open(io.BytesIO(jpeg)) as source:
        image=source.convert("RGB")
    w,h=image.size
    ratio=640/max(w,h)
    image=image.resize((max(1,round(w*ratio)),max(1,round(h*ratio))),Image.Resampling.LANCZOS)
    if souris:
        w,h=image.size
        traits=ImageDraw.Draw(image,"RGBA")
        for repere in (*range(0,1000,100),999):
            x,y=round((w-1)*repere/999),round((h-1)*repere/999)
            traits.line((x,0,x,h-1),fill=(237,248,255,51))
            traits.line((0,y,w-1,y),fill=(237,248,255,51))
            traits.text((min(x+2,w-23),2),str(repere),fill="white",stroke_width=1,stroke_fill="black")
            traits.text((2,min(y+2,h-12)),str(repere),fill="white",stroke_width=1,stroke_fill="black")
        if pointeur is not None and viewport is not None:
            x,y=(round(v*max(0,d-1)/max(1,source_d-1)) for v,d,source_d in zip(pointeur,(w,h),viewport))
            for couleur, large in (("black",4),("white",2)):
                traits.line((x-8,y,x+8,y),fill=couleur,width=large)
                traits.line((x,y-8,x,y+8),fill=couleur,width=large)
    return image


def planche13b(vues):
    planche=vision_coach11(vues)
    with Image.open(io.BytesIO(vues[-1])) as image:
        image=image.convert("RGB")
    w,h=image.size
    bande=max(1,round(.12*h))
    resultat=Image.new("RGB",(max(w,planche.width),planche.height+2*bande))
    resultat.paste(planche,(0,0))
    resultat.paste(image.crop((0,0,w,bande)),(0,planche.height))
    resultat.paste(image.crop((0,h-bande,w,h)),(0,planche.height+bande))
    return resultat


class Effet13B:
    def __init__(self):
        self.attendu=None
        self.precedent=None
        self.repetitions=0

    def emettre(self, plan, image, t):
        if image is not None and plan not in (["wait"],["continue"]):
            self.attendu = (tuple(plan),image,t)

    def observer(self, image, t, accepte=True):
        if self.attendu is None:
            return
        if not accepte:
            self.attendu=None
            return
        plan, avant, debut=self.attendu
        if image is None or t-debut<.19:
            return
        delta=fraction_mouvement12(avant,image)
        if delta<DELTA13B and t-debut<.39:
            return
        self.attendu=None
        echec=delta<DELTA13B
        self.repetitions=self.repetitions+1 if echec and self.precedent and self.precedent[0]==plan else int(echec)
        self.precedent=(plan,delta)

    def texte(self):
        if self.precedent is None:
            return "LAST: unknown"
        plan,delta=self.precedent
        action=" > ".join(plan)
        if delta>=DELTA13B:
            return f"LAST: {action} -> moved {delta:.1%}"
        return (f"LAST: {action} -> NO_EFFECT (blocked or missed; choose a different direction, key or exact grid X,Y)"
                + (f"\nAVOID_NOW: {action}" if self.repetitions>=2 else ""))


class ClientQwen13B(ClientQwen12):
    tokens_acteur=76
    tokens_coach=88

    def __call__(self, image, dyn, *, systeme, stable, schema=None, coach=False):
        buf=io.BytesIO()
        image.save(buf,format="JPEG",quality=83)
        data={"model":"phase11-qwen","temperature":0,"max_tokens":self.tokens_coach if coach else self.tokens_acteur,
              "chat_template_kwargs":{"enable_thinking":False},
              "messages":[{"role":"system","content":systeme},{"role":"user","content":[
                  {"type":"text","text":stable+"\n"+dyn},
                  {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+
                                                     base64.b64encode(buf.getvalue()).decode("ascii")}}]}]}
        if schema is not None:
            data["response_format"]=schema
        req=Request(self.url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with self.opener.open(req,timeout=8 if coach else 5) as rep:
            sortie=json.load(rep)
        usage=sortie.get("usage") or {}
        choix=sortie["choices"][0]
        cache=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return choix["message"].get("content") or "", int(cache or 0), int(usage.get("prompt_tokens") or 0), choix.get("finish_reason")


def relais13b(image,dyn,*,systeme,stable,schema=None,coach=False):
    if coach:
        return "STATE: PLAYING\nMECHANICS: motion\nSTRATEGY: explore",0,0,"stop"
    m=re.search(r"Legal keys: ([\w]+)",systeme)
    plan=[m[1] if m and m[1]!="none" else "wait"]
    return json.dumps({"see":"avatar near path","plan":plan}),0,0,"stop"


class AgentPhase13B(AgentPhase12):
    marge_prefetch13b=.21
    prompt_acteur13b=ACTEUR13B
    construire_schema13b=staticmethod(schema13b)
    client13b=ClientQwen13B

    def __init__(self, backend=None):
        if backend is None:
            mode=os.environ.get("GGA_PHASE13B_BACKEND") or os.environ.get("GGA_PHASE11_BACKEND")
            backend=relais13b if mode=="relais" else self.client13b()
        super().__init__(backend)
        self.etat13b()

    def etat13b(self):
        self.schema13b=None
        self.grammaire13b=None
        self.systeme_coach13b=None
        self.effet13b=Effet13B()
        self.memoire13b=deque(maxlen=24)
        self.suivante_capture13b=0.
        self.programme_fin13b=0.
        self.dernier_changement13b=0.
        self.prochain_coach=8.
        self.dernier_coach=-20.
        self.dernier_declenchement13b=False
        self.relance13b=()
        self.derniere_relance13b=-20.
        self.controles_verifies13b="unknown"
        self.contexte_controles_fige13b=False

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        self.etat13b()

    def _observer13b(self, obs, t):
        avant=self.precedent_visuel
        self._quantifier(obs.image,obs,t)
        vue=self.precedent_visuel
        if avant is not None and vue is not None:
            delta=fraction_mouvement12(avant,vue)
            self.mouvements.append(delta)
            if delta>=DELTA13B:
                self.dernier_changement13b=t
        self.effet13b.observer(vue,t,(obs.last_action or {}).get("ok") is not False)
        if obs.image and t>=self.suivante_capture13b:
            self.memoire13b.append((t,obs.image))
            self.suivante_capture13b=t+.45
        if t>=4. and not self.contexte_controles_fige13b:
            effets=[f"{cle} {median(p[2] for p in pts):.1f}% visual change"
                    for cle,pts in self.effets.items() if len(pts)>=2]
            self.controles_verifies13b=", ".join(effets[:4]) or "unknown"
            self.contexte_controles_fige13b=True

    def _init13b(self, obs, tools):
        but=str(obs.info.get("description",""))
        controles=str(obs.info.get("controls",""))
        self.cap,self.ops12=capacites13b(controles,but,tools)
        self.schema13b=self.construire_schema13b(self.cap,self.ops12)
        self.grammaire13b=re.compile(syntaxe13b(self.cap,self.ops12))
        cles=", ".join(self.cap.cles.values()) or "none"
        formats={"m":"m500,500","c":"c500,500","r":"r500,500","h":"h500,500","d":"d200,500>700,500"}
        souris=", ".join(f"{formats[k]} {v}" for k,v in self.ops12.items()) or "none"
        commun=f"Goal: {compact_brief10(but,600)}\nControls: {compact_brief10(controles,620)}\nLegal keys: {cles}\nPointer ops (grid 0..999): {souris}"
        self.systeme12=self.prompt_acteur13b+"\n"+commun
        self.systeme_coach13b=COACH13B+"\n"+commun
        autorisees={k.casefold():k for k in self.cap.cles.values()}
        self.relance13b=tuple(dict.fromkeys(k for m in KEY_START13B.finditer(controles)
                if (k:=autorisees.get(m[1].casefold()) or
                       (next(iter(autorisees.values()),None) if m[1].casefold()=="any key" else None))))

    def _prompts13b(self, obs):
        stable=f"VERIFIED_CONTROLS: {self.controles_verifies13b}\nPlaybook: {self.playbook or 'read the scene'}"
        held=obs.held or {}
        cours="+".join([*(held.get("keys") or []),*(held.get("buttons") or [])]) or "none"
        dyn=f"IN_FLIGHT: {cours}\n{self.effet13b.texte()}\nRecent: {' | '.join(list(self.actions_vlm12)[-3:]) or 'none'}"
        return stable,dyn

    def _vision_acteur13b(self, jpeg, pointeur, viewport, souris, dyn, stable, systeme, schema):
        debut=perf_counter()
        image=vision13b(jpeg,souris,pointeur,viewport)
        rep=self.vlm(image,dyn,systeme=systeme,stable=stable,schema=schema)
        return *rep, 1000*(perf_counter()-debut)

    def _vision_coach13b(self, vues, dyn, stable, systeme):
        debut=perf_counter()
        rep=self.vlm(planche13b(vues),dyn,systeme=systeme,stable=stable,coach=True)
        return *rep,1000*(perf_counter()-debut)

    def _coach13b(self, obs, t, maintenant, reste):
        alerte=(self.etat_semantique=="GAME_OVER" or
                self.effet13b.repetitions>=2 and t-self.dernier_changement13b>=3.)
        urgent=alerte and not self.dernier_declenchement13b and t-self.dernier_coach>=8.
        if not alerte:
            self.dernier_declenchement13b=False
        if self.a_venir or self.coach_venir or obs.image is None or len(self.memoire13b)<3:
            return False
        if not urgent and (t<self.prochain_coach or reste<.55):
            return False
        frames=list(self.memoire13b)
        premier, second = (min(frames[:-1],key=lambda item:abs(item[0]-(t-age))) for age in (8.,3.))
        vues=tuple(item[1] for item in dict.fromkeys((premier,second,(t,obs.image))))
        if len(vues)<3 and not urgent:
            return False
        stable,dyn=self._prompts13b(obs)
        futur=self.coach_pool.submit(self._vision_coach13b,vues,dyn,stable,self.systeme_coach13b)
        self.coach_venir=(self.index_partie,maintenant,futur)
        self.dernier_coach,self.prochain_coach=t,t+16.
        self.dernier_declenchement13b=alerte
        self.statistiques["coach_demandes"]+=1
        return True

    def _lire_plan_acteur13b(self, texte, fin):
        return lire_plan12(texte)

    def _compiler_plan_acteur13b(self, plan, w, h, held):
        return plan,compiler13b(plan,self.cap,self.ops12,w,h,held)

    def _plan13b(self, obs, t, maintenant, w, h):
        if self.a_venir is None or not self.a_venir[-1].done():
            return
        partie, origine_t, origine, futur=self.a_venir
        self.a_venir=None
        try:
            texte,cache,prompt,stop,ms=futur.result()
            if partie!=self.index_partie:
                return
            self.statistiques["reponses"]+=1
            self.statistiques["acteur_tokens_cache"]+=cache
            self.statistiques["acteur_tokens_prompt"]+=prompt
            self.statistiques["acteur_tronques"]+=stop=="length"
            self.latences_inference_ms.append(ms)
            self.cache_acteur.append(cache)
            see,plan=self._lire_plan_acteur13b(texte,stop)
            if see:
                self.see_exemples.append({"t_s":origine_t,"see":see,"plan":plan})
            conforme=plan and (plan in (["wait"],["continue"]) or
                               all(p not in {"wait","continue"} and self.grammaire13b.fullmatch(p) for p in plan))
            if conforme:
                plan,action=self._compiler_plan_acteur13b(plan,w,h,(obs.held or {}).get("keys") or ())
            else:
                action=None
            if action is None:
                self.reponses_invalides.append(texte[:240])
                return
            self.statistiques["macros_strictes"]+=1
            self.statistiques["macros_compilees"]+=1
            self.reponses_valides.append(texte[:240])
            if max(t-origine_t,maintenant-origine)>self.age_max:
                self.statistiques["conseils_perimes"]+=1
                return
            if GAME_OVER13B.search(see):
                self.etat_semantique="GAME_OVER"
            elif see and self.etat_semantique=="GAME_OVER":
                self.etat_semantique="UNKNOWN"
            self.macro_prete=(action,plan,origine_t,origine)
        except ERREURS12 as e:
            self.statistiques["erreurs_inference"]+=1
            self.erreurs_vlm.append(f"{type(e).__name__} {e}"[:240])

    def _acteur_disponible13b(self):
        return not self.a_venir and not self.coach_venir

    def _soumettre_acteur13b(self, *args):
        return self.executant.submit(self._vision_acteur13b,*args)

    def _macro_applicable13b(self, action, plan, reste):
        return action if reste<=.42 or action.tool=="skip" else None

    def _suivante13b(self, obs, t, maintenant, w, h, reste):
        latence=median(list(self.latences_inference_ms)[-12:])/1000 if self.latences_inference_ms else .35
        if self._acteur_disponible13b() and not self.macro_prete and obs.image and reste<=latence+self.marge_prefetch13b:
            stable,dyn=self._prompts13b(obs)
            pointeur=_curseur11((obs.held or {}).get("pointer"))
            futur=self._soumettre_acteur13b(obs.image,pointeur,(w,h),bool(self.ops12),
                                          dyn,stable,self.systeme12,self.schema13b)
            self.a_venir=(self.index_partie,t,maintenant,futur)
            self.statistiques["demandes"]+=1

    def _apres_macro13b(self, obs, action, plan, t, maintenant, w, h, reste):
        if action.tool!="skip":
            self._coach13b(obs,t,maintenant,reste)

    def _proposer_relance13b(self,t,w,h,reste):
        if (reste<=.05 and self.relance13b and t-self.dernier_changement13b>=3.
                and t-self.derniere_relance13b>=5. and self.etat_semantique in {"MENU","GAME_OVER"}):
            cle=self.relance13b[self.statistiques["relances_brief13b"]%len(self.relance13b)]
            action=compiler13b([cle,cle],self.cap,self.ops12,w,h)
            if action:
                self.derniere_relance13b=t
                self.statistiques["relances_brief13b"]+=1
                return action
        return None

    def _step10(self,obs,tools,maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour+=1
        self.dernier_temps=t=float(obs.elapsed_s)
        w,h=int(obs.info.get("width",1600)),int(obs.info.get("height",1000))
        self.statistiques["decisions"]+=1
        if self.cap is None:
            self._init13b(obs,tools)
        if self.origine_appliquee12 is not None:
            ok=(obs.last_action or {}).get("ok")
            self.statistiques["macros_accusees"]+=ok is True
            self.statistiques["refus"]+=ok is False
            if ok is True:
                self.ages_application_sdk_ms.append(1000*(t-self.origine_appliquee12))
            self.origine_appliquee12=None
        self._observer13b(obs,t)
        self._recevoir_coach12(maintenant)
        self._plan13b(obs,t,maintenant,w,h)
        reste=max(0.,min(self.programme_fin13b-t,float(obs.program_left_s)))
        if self.macro_prete:
            action,plan,origine_t,origine=self.macro_prete
            age=max(t-origine_t,maintenant-origine)
            if age>self.age_max:
                self.macro_prete=None
            elif (action:=self._macro_applicable13b(action,plan,reste)) is not None:
                self.macro_prete=None
                if action.tool!="skip":
                    self.ages_application_ms.append(1000*age)
                    self.origine_appliquee12=origine_t
                    self.actions_vlm12.append(" > ".join(plan))
                    self.effet13b.emettre(plan,self.precedent_visuel,t)
                    pas=action.params.get("steps",())
                    budget=sum(p["duration_ms"] for p in pas) if pas else HORIZON13B
                    self.programme_fin13b=t+budget/1000
                    self.statistiques["macros_emises"]+=1
                    reste=max(0.,budget/1000)
                self._apres_macro13b(obs,action,plan,t,maintenant,w,h,reste)
                return self._commander10(action)
        if self._coach13b(obs,t,maintenant,reste):
            return self._commander10(Action("skip",{},{"phase":"coach13b"}))
        self._suivante13b(obs,t,maintenant,w,h,reste)
        if action:=self._proposer_relance13b(t,w,h,reste):
            return self._commander10(action)
        return self._commander10(Action("skip",{},{"phase":"continuite13b"}))
