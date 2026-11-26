"""Generalist VLM actor with temporal routing, interruptible actions and episode learning."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import deque
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from urllib.request import Request

from PIL import Image, ImageChops, ImageDraw

from agent.phase10 import compact_brief10
from agent.phase11 import _curseur11
from agent.phase12 import AgentPhase12, ClientQwen12, ERREURS12, fusion_playbook12, lire_plan12
from agent.protocole import Action, grille_vers_pixels, verifier_cles_chaine
from gga.protocol import NAMED_KEYS, normalize_key, valid_key, validate


HOSTILE13, BENIGN13, TURN13 = "HOSTILE_REALTIME", "BENIGN_REALTIME", "TURN_BASED"
POINTEUR13 = re.compile(r"([mcrhd])\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*>\s*(\d{1,3})\s*,\s*(\d{1,3}))?", re.I)
DUREE13 = re.compile(r"(.+?)\s*>\s*(\d{2,3})\s*ms", re.I)
CLE_PHRASE13 = re.compile(r"(?:press|tap|hold)\s+['\"]?([\w-]+)['\"]?(?:\s+to\s+(?:start|restart|continue|resume)(?:\s+the game)?)?",re.I)
POINTEUR_PHRASE13 = re.compile(r"(left[- ]click|right[- ]click|click|move|hover)\s*\(?\s*(\d{1,3})[ ,]+(\d{1,3})\s*\)?",re.I)
REPRISE13 = re.compile(r"\b(?:press|tap)\s+['\"]?([\w-]+|any key)['\"]?\s+to\s+(?:start|begin|restart|resume|play again)\b",re.I)
REPRISE_CLIC13 = re.compile(r"\b(?:click|select)\b[^.!?;\n]{0,28}\b(?:play|start|retry|restart|resume)\b",re.I)
TOUCHE_LIBRE13 = re.compile(r"\b(?:any|a) key\s+to\s+(?:start|begin|restart|resume)\b",re.I)
IMPULSION_LIBRE13 = re.compile(r"(?:press|tap)\s+(?:any|a) key(?:\s+to\s+.*)?",re.I)
DIRECTION_PHRASE13 = re.compile(r"(?:move|go|walk|steer|fly)\s+(up|down|left|right)(?:\s+(?:to|toward)\s+.*)?",re.I)
SOURIS13 = re.compile(r"\b(?:mouse|pointer|cursor|click|hover|drag|souris|clic)\b", re.I)
ETAT13 = re.compile(r"\b(game[ -]over|defeat|you lost|restart screen|main menu|title screen|menu)\b", re.I)
ACTEUR13 = (
    'Play the unknown game toward the public goal using the current screen. Output a compact JSON object '
    '{"see":"avatar, objective or nearest danger in 3-6 words","plan":["intent"]}. Read NOW first and use '
    'EARLIER to infer movement and danger. Use visible button positions instead of guessing menu inputs. '
    'Every plan item must be executable. Example output: {"see":"menu, start centered","plan":["c500,500"]}. '
    'Use the exact key or simultaneous keys joined by +. Mouse grid 0..999: "m500,500" move, '
    '"c500,500" left click, "r500,500" right click, "h500,500" hold left, '
    '"d200,500>700,500" drag from start to end. Keyboard and mouse can share an intent: "w+c500,500". '
    'Optional per-intent duration: "ArrowRight > 300ms". A click is one pulse. '
    'Use a single held intent for ongoing movement or fire, a short tap for one-step movement. '
    'Use "wait" only for a visible reason. IN_FLIGHT is already underway while you think. '
    'If repeated input has no useful effect, try a different route or mechanic. '
    'If the scene is a menu or game over, identify it in see and act on the visible start or retry control.'
)
COACH13 = (
    "Review chronological frames and native-detail HUD strips. Retain mechanics supported by observed "
    "changes. Attribute failures only when the before/after evidence supports it. Prefer a concrete "
    "tactic that can be tried in the next life. Reply with four short lines: STATE: MENU|PLAYING|GAME_OVER, "
    "MECHANICS:, STRATEGY:, AVOID:. Use unknown for uncertain evidence."
)
PARTIE_PLAN13 = (r"(?:[mcrh][0-9]{1,3},[0-9]{1,3}|d[0-9]{1,3},[0-9]{1,3}>[0-9]{1,3},[0-9]{1,3}"
                 r"|[A-Za-z][A-Za-z0-9]{1,18}|[A-Za-z0-9/_.=,\[\]!-])")
SYNTAXE_PLAN13 = rf"^{PARTIE_PLAN13}(\+{PARTIE_PLAN13}){{0,4}}( *> *[0-9]{{2,3}}ms)?$"
SCHEMA_ACTEUR13 = {
    "type":"json_schema", "json_schema":{"name":"action_plan","strict":True,"schema":{
        "type":"object","additionalProperties":False,"required":["see","plan"],
        "properties":{"see":{"type":"string","maxLength":96},"plan":{"type":"array","minItems":1,
            "maxItems":4,"items":{"type":"string","minLength":1,"maxLength":64,"pattern":SYNTAXE_PLAN13}}}}}}


@dataclass
class Capacites13:
    outils: frozenset
    touches: tuple
    enum: frozenset | None
    pointeur: bool
    demarrage_libre: bool

    def cle(self, cle):
        if self.enum is not None:
            return cle if cle in self.enum else next((k for k in self.enum if k.casefold()==cle.casefold()), None)
        return normalize_key(cle) if self.outils & {"press_key","key_down","sequence"} and valid_key(cle) else None

    def verifier(self, action, largeur, hauteur):
        if action.tool not in self.outils:
            return None
        try:
            verifier_cles_chaine(action.params)
            verifier_cles_chaine(action.meta)
            validate(action.tool, action.params, largeur, hauteur)
        except (TypeError, ValueError, OverflowError):
            return None
        return action


def capacites13(controles, outils):
    noms = frozenset(t.name for t in outils)
    enums = [t.parameters.get("properties",{}).get("key",{}).get("enum")
             for t in outils if t.name in {"press_key","key_down","key_up"}]
    limite = frozenset(k for e in enums if e is not None for k in e)
    # An open schema accepts printable characters and named keys; the brief
    # prioritizes suggestions without removing legal keys from the compiler.
    enum = limite if enums and all(e is not None for e in enums) else None
    if enum is None:
        mots = re.findall(r"(?<!\w)(?:Arrow\s*(?:Up|Down|Left|Right)|Spacebar|[A-Za-z0-9]+)(?!\w)", controles, re.I)
        mots = [m for m in mots if len(m)==1 or normalize_key(m.replace(" ","")) in NAMED_KEYS]
        touches = list(dict.fromkeys(normalize_key(m.replace(" ","")) for m in mots if valid_key(m.replace(" ",""))))
        if re.search(r"\barrow\s+keys?\b", controles, re.I):
            touches.extend(k for k in ("ArrowLeft","ArrowRight","ArrowUp","ArrowDown") if k not in touches)
        if re.search(r"\bWASD\b", controles, re.I):
            touches.extend(k for k in "wasd" if k not in touches)
    else:
        touches = sorted(enum)
    pointeur = bool(noms & {"click","move","drag"} and SOURIS13.search(controles))
    return Capacites13(noms, tuple(touches), enum, pointeur, bool(TOUCHE_LIBRE13.search(controles)))


def compiler13(plan, cap, w, h, regime, horizon):
    if not plan:
        return None, ()
    intentions = []
    for entier in plan:
        texte = entier.strip()
        ms = None
        if duree := DUREE13.fullmatch(texte):
            texte, ms = duree[1], min(800,max(50,int(duree[2])))
        if cap.demarrage_libre and IMPULSION_LIBRE13.fullmatch(texte):
            texte = next(iter(cap.touches),"Space")
        if nom := CLE_PHRASE13.fullmatch(texte):
            texte = nom[1]
        if direction := DIRECTION_PHRASE13.fullmatch(texte):
            touche = "Arrow"+direction[1].capitalize()
            if touche in cap.touches:
                texte=touche
        cles, point = [], None
        if texte.casefold() not in {"wait", "continue"}:
            for terme in (x.strip() for x in texte.split("+")):
                if courte := POINTEUR_PHRASE13.fullmatch(terme):
                    verbe= courte[1].casefold()
                    code = "r" if verbe.startswith("right") else "m" if verbe in {"move","hover"} else "c"
                    terme = f"{code}{courte[2]},{courte[3]}"
                if (p := POINTEUR13.fullmatch(terme)) and point is None:
                    op = p[1].lower()
                    if {"d":"drag","m":"move","h":"click","c":"click","r":"click"}[op] not in cap.outils:
                        return None, ()
                    if (op == "d") != (p[4] is not None):
                        return None, ()
                    point = (op, *(int(a) for a in p.groups()[1:] if a is not None))
                elif cle := cap.cle(terme):
                    if cle not in cles:
                        cles.append(cle)
                else:
                    return None, ()
        intentions.append((cles, point, ms, texte.casefold()))

    if len(intentions) == 1:
        cles,p,_,texte = intentions[0]
        if texte == "continue":
            return cap.verifier(Action("skip",{},{"phase":"vlm13"}),w,h), ()
        if "sequence" not in cap.outils:
            if len(cles)==1 and not p:
                return cap.verifier(Action("press_key",{"key":cles[0]}),w,h), ((tuple(cles),"",0,0),)
            if not cles and p and p[0] in {"c","r","m"}:
                op,x,y = p
                params = grille_vers_pixels({"x":x,"y":y}, w,h)
                if op != "m":
                    params["button"] = "left" if op=="c" else "right"
                return cap.verifier(Action("move" if op=="m" else "click",params),w,h), (((),op,x//80,y//80),)
    if "sequence" not in cap.outils or any(texte=="continue" for _,_,_,texte in intentions):
        return None, ()
    etapes, signatures, clics = [], [], set()
    discret = regime == TURN13

    def pas(cles, boutons, ms, xy=()):
        return {"keys":cles,"buttons":boutons,"duration_ms":ms,
                **({"x":xy[0],"y":xy[1]} if xy else {})}

    poids = sum(ms or 200 for _,_,ms,_ in intentions)
    for cles,p,ms,_ in intentions:
        dt = max(50, round(horizon*(ms or 200)/poids))
        op,x,y,*fin = p or ("",0,0)
        xy = (x,y) if p else ()
        if op == "d":
            etapes += [pas(cles,[],50,xy),pas(cles,["left"],100,xy),
                       pas(cles,["left"],100,fin),pas([] if discret else cles,[],max(50,dt-250),fin)]
        elif op in ("c","r") or (op=="h" and discret):
            if p not in clics:
                clics.add(p)
                etapes += [pas(cles,[],50,xy), pas(cles,["left" if op=="c" else "right"],90,xy),
                           pas([] if discret else cles,[],max(50,dt-140),xy)]
            elif cles and not discret:
                etapes.append(pas(cles,[],dt,xy))
        elif discret and cles:
            etapes += [pas(cles,[],90,xy), pas([],[],max(110,dt-90),xy)]
        else:
            bouton = ["left"] if op=="h" and not discret else []
            etapes.append(pas(cles,bouton,dt,xy))
        signatures.append((tuple(sorted(cles)),op,x//80,y//80))
    if not etapes:
        return None, ()
    action = Action("sequence",grille_vers_pixels({"steps":etapes},w,h),{"phase":"vlm13"})
    return cap.verifier(action,w,h),tuple(signatures)


class Regime13:
    def __init__(self):
        self.samples = deque(maxlen=5)
        self.regime = BENIGN13

    def observer(self, mouvement, repos):
        if repos:
            self.samples.append(mouvement)
            if len(self.samples) >= 3:
                niveau = median(self.samples)
                self.regime = TURN13 if niveau < .003 else HOSTILE13 if niveau >= .014 else BENIGN13
        return self.regime


def repos_sans_entrees13(obs):
    held = obs.held or {}
    if held.get("keys") or held.get("buttons") or (obs.last_action or {}).get("tool") not in {None,"skip"}:
        return False
    pointe = _curseur11(held.get("pointer"))
    return not any(p.get("keys") or p.get("buttons") or (p.get("x") is not None
                   and (p["x"],p.get("y"))!=pointe) for p in obs.program or ())


def vue_mouvement13(jpeg):
    with Image.open(io.BytesIO(jpeg)) as im:
        return im.convert("RGB").resize((160,100),Image.Resampling.BILINEAR)


def mouvement_regional13(a,b):
    r,g,bleu=ImageChops.difference(a,b).split()
    delta=ImageChops.lighter(r,ImageChops.lighter(g,bleu))
    zones=[sum(delta.crop((x,y,x+40,y+25)).histogram()[19:])/1000
           for y in range(0,100,25) for x in range(0,160,40)]
    zones.sort(reverse=True)
    # A small moving object may disappear from a global average.
    return max(sum(zones)/16.,.4*zones[0]+.15*zones[1])


def boucle13(plans):
    if len(plans) < 4:
        return False
    a,b,c,d = list(plans)[-4:]
    return bool(a and b and a==c and b==d and any(cles or op for p in (a,b) for cles,op,*_ in p))


def distant13(jpeg, taille, pointeur=None):
    with Image.open(io.BytesIO(jpeg)) as image:
        vue = image.convert("RGB")
    w,h = vue.size
    vue = vue.resize((max(1,round(w*taille/max(w,h))),max(1,round(h*taille/max(w,h)))),
                     Image.Resampling.LANCZOS)
    if pointeur is not None:
        w,h = vue.size
        d = ImageDraw.Draw(vue,"RGBA")
        for coord in (0,250,500,750,999):
            x,y = round(coord*(w-1)/999),round(coord*(h-1)/999)
            d.line((x,0,x,h-1),fill=(255,255,255,59))
            d.line((0,y,w-1,y),fill=(255,255,255,59))
            d.text((min(x,w-26),2),str(coord),fill="white",stroke_width=1,stroke_fill="black")
            d.text((2,min(y,h-14)),str(coord),fill="white",stroke_width=1,stroke_fill="black")
        if pointeur:
            x,y = round(pointeur[0]*(w-1)/999),round(pointeur[1]*(h-1)/999)
            d.line((x-8,y,x+8,y),fill="white",width=2)
            d.line((x,y-8,x,y+8),fill="white",width=2)
    return vue


def vision13(courante, ancienne, taille, pointeur):
    actuelle=distant13(courante,taille,pointeur)
    if not ancienne or ancienne==courante:
        return (actuelle,)
    return distant13(ancienne,taille,() if pointeur is not None else None), actuelle


def vision_coach13(frames):
    images = [distant13(f,320) for f in frames]
    with Image.open(io.BytesIO(frames[-1])) as im:
        native = im.convert("RGB")
    w,h = native.size
    bande = max(1,round(.12*h))
    hud = Image.new("RGB",(w,2*bande))
    hud.paste(native.crop((0,0,w,bande)),(0,0))
    hud.paste(native.crop((0,h-bande,w,h)),(0,bande))
    return (*images,hud)


def dhash13(image):
    pixels = image.resize((9,8),Image.Resampling.BILINEAR).tobytes()
    return sum((pixels[(i//8)*9+i%8] > pixels[(i//8)*9+i%8+1])<<i for i in range(64))


class Vies13:
    def __init__(self):
        self.debut = None
        self.meilleur_s = 0.
        self.meilleur = {}
        self.regressions = 0
        self.survies = []

    def transition(self, etat, t, regles):
        if etat == "PLAYING" and self.debut is None:
            self.debut = t
        elif etat in {"MENU","GAME_OVER"} and self.debut is not None:
            survie = max(0., t-self.debut)
            self.debut = None
            if survie < 1.:
                return None
            self.survies.append(survie)
            if survie > self.meilleur_s:
                self.meilleur_s, self.meilleur = survie, dict(regles)
                self.regressions = 0
            elif survie < .6*self.meilleur_s:
                self.regressions += 1
                if self.regressions >= 2 and self.meilleur:
                    self.regressions = 0
                    return dict(self.meilleur)
            else:
                self.regressions = 0
        return None


class ClientQwen13(ClientQwen12):
    def __call__(self, images, dynamic, *, stable, systeme, coach=False, thinking=False, tokens=80):
        pieces = [{"type":"text","text":stable+"\n"+dynamic+"\n"+
                   ("Oldest first, then NOW, then HUD." if coach else "EARLIER then NOW." if len(images)>1 else "NOW.")}]
        for vue in images:
            buf = io.BytesIO()
            vue.save(buf,format="JPEG",quality=84)
            pieces.append({"type":"image_url","image_url":{"url":
                "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")}})
        data = {"model":"phase11-qwen","temperature":0,"max_tokens":tokens,
                "chat_template_kwargs":{"enable_thinking":thinking},
                "messages":[{"role":"system","content":systeme},{"role":"user","content":pieces}]}
        if thinking:
            data["custom_params"] = {"thinking_budget": 44 if coach else 32}
        if not coach:
            data["response_format"] = SCHEMA_ACTEUR13
        req = Request(self.url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with self.opener.open(req,timeout=7 if thinking else 5) as rep:
            reponse=json.load(rep)
        usage = reponse.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        choix = reponse["choices"][0]
        return (choix["message"].get("content") or "",int(details.get("cached_tokens",0) or 0),
                int(usage.get("prompt_tokens",0) or 0),choix.get("finish_reason"))


def relais_vlm13(images, texte, *, stable, systeme, coach=False, thinking=False,tokens=80):
    if coach:
        return "STATE: PLAYING\nMECHANICS: movement\nSTRATEGY: explore\nAVOID: loops", 0, 0, "stop"
    m = re.search(r"Legal keys: ([\w]+)",systeme)
    return json.dumps({"see":"avatar near path","plan":[m[1] if m and m[1]!="none" else "wait"]}),0,0,"stop"


class AgentPhase13(AgentPhase12):
    def __init__(self, backend=None):
        mode = os.environ.get("GGA_PHASE13_BACKEND") or os.environ.get("GGA_PHASE11_BACKEND")
        if backend is None:
            backend = relais_vlm13 if mode=="relais" else ClientQwen13()
        super().__init__(backend)
        self.statistiques["phase13"] = 1
        self.etat13()

    def etat13(self):
        self.regime13 = Regime13()
        self.vies13 = Vies13()
        self.etat_semantique = "UNKNOWN"
        self.derniere_empreinte13 = None
        self.transition_visuelle13 = -10.
        self.playbook13 = {}
        self.epoch13 = 0
        self.cibles13 = deque(maxlen=6)
        self.cible13 = None
        self.alerte_cible13 = False
        self.dernier_coach = -20.
        self.demain13 = 0.
        self.rejets13 = 0
        self.relances13 = ()
        self.derniere_relance13 = -20.
        self.vue_repos13 = None
        self.fin_sonde_repos13 = -1.
        self.indices_jeu13 = 0

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        self.etat13()

    def _mesurer13(self, obs, t):
        self._quantifier12(obs.image,obs,t)
        image = self.precedent_visuel
        repos = bool(obs.image and repos_sans_entrees13(obs))
        nouvelle = vue_mouvement13(obs.image) if repos else None
        if self.vue_repos13 is not None and nouvelle is not None:
            self.regime13.observer(mouvement_regional13(self.vue_repos13,nouvelle), True)
            self.statistiques["mesures_repos13"] += 1
        self.vue_repos13 = nouvelle
        if image is not None:
            empreinte = dhash13(image)
            if self.derniere_empreinte13 is not None and (empreinte^self.derniere_empreinte13).bit_count()>=18:
                self.transition_visuelle13 = t
            self.derniere_empreinte13 = empreinte
        if self.cible13 and t-self.cible13[2]>=.35:
            cible, valeur, _ = self.cible13
            insignifiant = self.mouvement12 < max(.008, valeur*1.12)
            self.cibles13.append((cible,insignifiant))
            self.alerte_cible13 = sum(c==cible and u for c,u in self.cibles13)>=3
            self.cible13 = None
        self.loop12 = boucle13(self.plans12)

    def _etat_visuel13(self, etat, t):
        ancien=self.etat_semantique
        if etat==ancien:
            return False
        if ancien=="PLAYING" or etat=="PLAYING":
            self.epoch13 += 1
        if etat=="PLAYING" and ancien in {"MENU","GAME_OVER"} and self.fin_sonde_repos13<0:
            self.regime13=Regime13()
            self.vue_repos13=None
            self.fin_sonde_repos13=t+.8
            self.statistiques["sondes_apres_menu13"]+=1
        restauration=self.vies13.transition(etat,t,self.playbook13)
        if restauration:
            self.playbook13=restauration
            self.statistiques["rollback_playbook"]+=1
        self.etat_semantique=etat
        return bool(restauration)

    def _inferer13(self, vues, dynamic, stable, systeme, thinking, tokens, coach=False):
        debut=perf_counter()
        if coach:
            images=vision_coach13(vues)
        else:
            images=vision13(*vues)
        texte,cache,prompt,stop=self.vlm(images,dynamic,stable=stable,systeme=systeme,
                                         coach=coach,thinking=thinking,tokens=tokens)
        return texte,cache,prompt,stop,1000*(perf_counter()-debut)

    def _recevoir13(self,t,maintenant,w,h):
        if self.coach_venir and self.coach_venir[-1].done():
            partie, epoch, origine, futur = self.coach_venir
            self.coach_venir=None
            try:
                texte,cache,prompt,_,ms=futur.result()
                self.latences_coach_ms.append(ms)
                self.statistiques["coach_reponses"]+=1
                self.statistiques["coach_tokens_cache"]+=cache
                self.statistiques["coach_tokens_prompt"]+=prompt
                maj=fusion_playbook12(self.playbook13,texte)
                if maj and partie==self.index_partie and epoch==self.epoch13 and maintenant-origine<8.:
                    if not self._etat_visuel13(maj["STATE"],t):
                        self.playbook13=maj
                    self.statistiques["coach_appliques"]+=1
            except ERREURS12:
                self.statistiques["coach_erreurs"]+=1
        if not self.a_venir or not self.a_venir[-1].done():
            return
        partie, origine_t, origine, regime, horizon, futur=self.a_venir
        self.a_venir=None
        try:
            texte,cache,prompt,stop,ms=futur.result()
            if partie!=self.index_partie:
                return
            self.latences_inference_ms.append(ms)
            self.cache_acteur.append(cache)
            self.statistiques["reponses"]+=1
            self.statistiques["acteur_tokens_cache"]+=cache
            self.statistiques["acteur_tokens_prompt"]+=prompt
            self.statistiques["acteur_tronques"]+=stop=="length"
            see,plan=lire_plan12(texte)
            if see:
                self.see_exemples.append({"t_s":origine_t,"see":see,"plan":plan,"regime":regime})
            perime=max(t-origine_t,maintenant-origine) > (1.1 if regime==HOSTILE13 else 1.85)
            m=ETAT13.search(see)
            if not perime and m and (self.etat_semantique!="PLAYING" or t-self.transition_visuelle13<1.7 or self.immo>=5):
                etat="MENU" if "menu" in m[0].lower() or "title" in m[0].lower() else "GAME_OVER"
                self._etat_visuel13(etat,t)
            if not perime and see:
                self.indices_jeu13 = 0 if m else self.indices_jeu13+1
                if not m and (self.etat_semantique=="UNKNOWN" or self.indices_jeu13>=2
                              or t-self.transition_visuelle13<1.7):
                    self._etat_visuel13("PLAYING",t)
            action,sig=compiler13(plan,self.cap,w,h,regime,horizon)
            if action is None:
                self.reponses_invalides.append(texte[:240])
                self.rejets13 += 1
                return
            self.rejets13 = 0
            self.statistiques["macros_strictes"]+=1
            self.statistiques["macros_compilees"]+=1
            self.reponses_valides.append(texte[:240])
            if perime:
                self.statistiques["conseils_perimes"]+=1
                return
            self.macro_prete=(action,origine_t,origine,regime,horizon,sig," -> ".join(plan)[:76])
        except ERREURS12 as e:
            self.statistiques["erreurs_inference"]+=1
            self.erreurs_vlm.append(f"{type(e).__name__} {e}"[:240])
            self.rejets13 += 1

    def _prompts13(self,obs,regime,horizon):
        effets = [f"{k}: screen changed {median(x[2] for x in points):.1f}%" for k,points in self.effets.items()
                  if len(points)>=2]
        rappel=" | ".join(f"{k}: {v}" for k,v in self.playbook13.items() if v and k!="STATE")
        stable=f"VERIFIED_CONTROLS: {', '.join(effets[:5]) or 'unknown'}\nPlaybook: {rappel or 'observe'}"
        programme=obs.program or []
        volant=[f"{'+'.join(p.get('keys',[])+p.get('buttons',[])) or 'release'} until frame {p.get('end_frame')}"
                for p in programme[:3]]
        dynamique=(f"{regime}, horizon {horizon} ms.\nIN_FLIGHT: {', '.join(volant) or 'none'}"
                   f"\nTried: {' | '.join(list(self.actions_vlm12)[-3:]) or 'none'}"
                   f"\nRecent: {' '.join(list(self.recent12)[-3:])}")
        if self.alerte_cible13:
            dynamique+="\nREPEATED_TARGET_NO_EFFECT: choose a different target or expose a new area."
        if self.loop12:
            dynamique+="\nLOOP_DETECTED: change target or direction even if the background moves."
        if self.immo>=5:
            dynamique+="\nSTUCK: inspect the visible screen for a new action."
        return stable,dynamique

    def _step10(self,obs,tools,maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour+=1
        self.dernier_temps=t=float(obs.elapsed_s)
        w,h=int(obs.info.get("width",1600)),int(obs.info.get("height",1000))
        self.statistiques["decisions"]+=1
        if self.cap is None:
            but=str(obs.info.get("description",""))
            controles=str(obs.info.get("controls",""))
            self.cap=capacites13(controles,tools)
            self.relances13 = tuple(dict.fromkeys(
                cle for match in REPRISE13.finditer(controles)
                if (cle := (next(iter(self.cap.touches),"Space") if match[1].casefold()=="any key" else match[1]))
                and self.cap.cle(cle)))
            if "click" in self.cap.outils and REPRISE_CLIC13.search(controles):
                self.relances13 += ("c500,500",)
            touches=", ".join(self.cap.touches) or ("none listed; use keys stated in the brief" if self.cap.enum is None else "none")
            ops=", ".join(sorted(self.cap.outils)) or "none"
            self.systeme12=(f"{ACTEUR13}\nGoal: {compact_brief10(but,600)}"
                            f"\nControls: {compact_brief10(controles,650)}\nLegal keys: {touches}\nAllowed tools: {ops}")
        if self.origine_appliquee12 is not None:
            ok=(obs.last_action or {}).get("ok")
            self.statistiques["refus"]+=ok is False
            if ok is True:
                self.ages_application_sdk_ms.append(1000*(t-self.origine_appliquee12))
            self.origine_appliquee12=None
        self._mesurer13(obs,t)
        self._recevoir13(t,maintenant,w,h)
        regime=self.regime13.regime
        hors_jeu=self.etat_semantique in {"MENU","GAME_OVER"}
        decision_regime=TURN13 if hors_jeu else regime
        self.statistiques["regime_"+decision_regime]+=1
        reste=max(0.,float(obs.program_left_s))
        if t+1e-6<self.fin_sonde_repos13:
            if obs.image:
                self.frames11.append((t,obs.image))
            return self._commander10(Action("skip",{},{"phase":"sonde_repos13"}))
        if self.macro_prete and (self.macro_prete[3]!=TURN13 or reste<=.05):
            action,origine_t,origine,regime_produit,horizon,sig,description=self.macro_prete
            self.macro_prete=None
            age=max(t-origine_t,maintenant-origine)
            if age <= (1.1 if regime_produit==HOSTILE13 else 1.85):
                self.plans12.append(sig)
                self.actions_vlm12.append(description)
                self.ages_application_ms.append(1000*age)
                self.horizons_ms.append(horizon)
                self.origine_appliquee12=origine_t
                self.statistiques["macros_emises"]+=1
                self.demain13=t+(.4 if regime_produit==HOSTILE13 else horizon/1000)
                cibles=[(x,y) for _,op,x,y in sig if op in ("c","r")]
                if cibles:
                    self.cible13=(cibles[0],self.mouvement12,t)
                return self._commander10(action)
        latence=median(list(self.latences_inference_ms)[-9:])/1000 if self.latences_inference_ms else .35
        horizon=800 if decision_regime!=TURN13 else 400
        pret=t>=self.demain13-latence
        if not self.a_venir and not self.coach_venir and obs.image and (pret or reste<=.2):
            stable,dynamique=self._prompts13(obs,decision_regime,horizon)
            calme=hors_jeu or regime==BENIGN13 and self.mouvement12<.004 and reste>=.35
            coach_du=(len(self.frames_coach)>=3 and calme and t-self.dernier_coach >= (8 if hors_jeu else 20))
            if coach_du:
                self.dernier_coach=t
                self.coach_venir=(self.index_partie,self.epoch13,maintenant,self.coach_pool.submit(
                    self._inferer13,tuple(self.frames_coach),dynamique,stable,COACH13+"\n"+self.systeme12,
                    True,140,True))
                self.statistiques["coach_demandes"]+=1
            else:
                anciennes=[(ts,img) for ts,img in [*self.frames11,*(obs.history or ())] if .21<=t-ts<=.85]
                ancienne=min(anciennes,key=lambda item:abs(t-.4-item[0]))[1] if anciennes else None
                ptr=_curseur11((obs.held or {}).get("pointer"))
                grille=((round(999*ptr[0]/max(1,w-1)),round(999*ptr[1]/max(1,h-1))) if ptr else ()) if self.cap.pointeur else None
                vues=(obs.image,ancienne,512 if decision_regime==HOSTILE13 else 640,grille)
                thinking=decision_regime==TURN13 and self.etat_semantique=="PLAYING" and self.rejets13<2
                if self.rejets13 >= 2:
                    vues=(obs.image,None,vues[2],grille)
                    dynamique += "\nReturn one legal compact intent. Use exact names from the controls."
                futur=self.executant.submit(self._inferer13,vues,dynamique,stable,self.systeme12,
                                            thinking,160 if thinking else 76)
                self.a_venir=(self.index_partie,t,maintenant,decision_regime,horizon,futur)
                self.statistiques["demandes"]+=1
                self.statistiques["demandes_thinking"]+=thinking
        if obs.image:
            self.frames11.append((t,obs.image))
        if (reste<=.05 and self.rejets13>=2 and (hors_jeu or self.immo>=6) and self.relances13
                and self.etat_semantique!="PLAYING" and t-self.derniere_relance13>=5.):
            indice=self.statistiques["relances_brief"]%len(self.relances13)
            action,_=compiler13([self.relances13[indice]],self.cap,w,h,TURN13,200)
            if action:
                self.derniere_relance13=t
                self.statistiques["relances_brief"]+=1
                return self._commander10(action)
        return self._commander10(Action("skip",{},{"phase":"continuite13"}))
