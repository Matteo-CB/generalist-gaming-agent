"""Asynchronous browser-game control, grounded strategy and bounded visual history."""

from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import replace
import io
import json
import math
import re
from statistics import median
from threading import Thread
from time import perf_counter
from urllib.request import Request

import numpy as np
from PIL import Image

from agent.final23 import AgentPhase23Final
from agent.memoire22 import commande_test22
from agent.perception22 import Suivi22, direction22
from agent.phase21 import SOURIS_DROITE21, SOURIS_GAUCHE21, ecrire21
from agent.phase22 import Client22, INTERDITES_TEST22, RUPTURE21
from agent.phase23 import _cout23, lire23
from agent.protocole import Action


VECTEURS24 = {
    "ArrowLeft":(-1,0), "ArrowRight":(1,0), "ArrowUp":(0,-1), "ArrowDown":(0,1),
    "a":(-1,0), "d":(1,0), "w":(0,-1), "s":(0,1),
}
CLAVIER24 = (
    "Play the browser game shown in the current screenshot. Read its controls and objective. "
    "Keyboard DSL: tap KEY [N] sends N distinct key presses. hold KEY[+KEY] [MS] holds keys together. "
    "wait MS simply waits. Separate sequential commands with semicolons. Use a short tap for grid movement. "
    "Follow a safe TEST once when useful. Treat BLOCKED HERE as evidence about this position only. "
    "Prefer verified control effects over guesses. Reply with one DSL line, at most three actions. "
    "Never output prose, XML, or tool calls."
)
SOURIS24 = (
    "Play the browser game shown in the current screenshot. Read its controls and objective. "
    "Keyboard DSL: tap KEY [N], hold KEY[+KEY] [MS], wait MS. "
    "Pointer DSL: aim X Y moves ONLY the mouse cursor or crosshair. It never walks the character. "
    "Use the named keyboard keys to walk when the brief describes walking keys. "
    "click X Y clicks once, clicks X Y N clicks N times, rclick X Y right-clicks, "
    "drag X Y X2 Y2 drags, scroll X Y DY scrolls. Pointer coordinates use the 0–999 grid. "
    "hold KEY+Mouse X Y MS moves and shoots together when the game supports that combination. "
    "Check visible prerequisites before committing an interaction. Follow a safe TEST once when useful. "
    "Prefer verified control effects over guesses. Reply with one DSL line, at most three actions. "
    "Never output prose, XML, or tool calls."
)
STRATEGE24 = (
    "Diagnose progress in this unfamiliar browser game using the brief, evidence and screenshots. "
    "The final answer has one short line per field: STATE: menu|playing|over; SCORE: number or ?; "
    "SCORING: how points actually increase; CONTROLS_NOTE: observed anomaly or prerequisite; "
    "NEVER_DO: observed cause of defeat; PLAN: concrete steps; TEST: exact DSL command => observable result, or none. "
    "Use tap KEY, hold KEY 200, aim X Y, click X Y, or a short combination. Total TEST duration is at most 800 ms. "
    "aim X Y moves ONLY the cursor. It cannot change the character's position. Never repeat a refuted experiment. "
    "On a stall, compare THEN and NOW, name the specific obstacle, and propose a materially different first step. "
    "On death read the score and state from NOW and infer the cause from preceding images."
)
HYBRIDE24 = "ALWAYS keep moving while aiming/shooting when the game requires dodging. Avoid long stationary fire."
CHAMPS24 = {"STATE","SCORE","SCORING","CONTROLS_NOTE","NEVER_DO","PLAN","TEST"}
LIMITE_CHAMPS24 = {"STATE":7,"SCORE":20,"SCORING":80,"CONTROLS_NOTE":80,"NEVER_DO":70,"PLAN":140,"TEST":100}
SCHEMA_STRATEGE24 = {
    "type":"json_schema",
    "json_schema":{
        "name":"game_strategy",
        "strict":True,
        "schema":{
            "type":"object","additionalProperties":False,
            "properties":{
                k:{"type":"string","maxLength":n,**({"enum":["menu","playing","over"]} if k=="STATE" else {})}
                for k,n in LIMITE_CHAMPS24.items()
            },
            "required":list(LIMITE_CHAMPS24),
        },
    },
}
PENSEE24 = re.compile(r"(?is)<think>.*?</think>|<\s*/?\s*think\s*>")
TIR24 = re.compile(r"\bhold[ \t]+([\w+]+)[ \t]+((?:\d+[ \t]+){0,2}\d+)\b",re.I)


def final24(message):
    texte = str(message.get("content") or "")
    if "</think>" in texte.lower():
        texte = re.split(r"</think>",texte,flags=re.I)[-1]
    elif re.search(r"<\s*think\s*>",texte,re.I):
        return ""
    if not texte.strip():
        # A reasoning-only response may have run out of budget. Only accept an explicit final delimiter.
        raisonnement = str(message.get("reasoning_content") or "")
        if re.search(r"</think>",raisonnement,re.I):
            texte = re.split(r"</think>",raisonnement,flags=re.I)[-1]
    return PENSEE24.sub("",texte).strip()


def dsl24(texte):
    return re.sub(r"\bmove(?=[ \t]+(?:\d+|X)[ \t]+(?:\d+|Y)\b)", "aim", texte, flags=re.I)


def statique24(texte):
    for match in TIR24.finditer(texte):
        touches = set(match[1].casefold().split("+"))
        chiffres = match[2].split()
        if (touches & (SOURIS_GAUCHE21 | SOURIS_DROITE21) and len(chiffres) in (1,3) and int(chiffres[-1]) >= 400 and
                not touches.intersection(k.casefold() for k in VECTEURS24)):
            return True
    return False


def champs24(texte, *, hybride=False):
    if texte.lstrip().startswith("{"):
        try:
            objet=json.loads(texte)
        except ValueError:
            return {}
        if not isinstance(objet,dict):
            return {}
        entrees=((k,v) for k,v in objet.items() if isinstance(v,str) and "\n" not in v and "\r" not in v)
    else:
        entrees=(ligne.split(":",1) for ligne in texte.splitlines() if ":" in ligne)
    champs = {}
    for nom,valeur in entrees:
        nom, valeur = nom.strip().upper(), dsl24(valeur.strip())[:210]
        if (nom not in CHAMPS24 or valeur.casefold() in ("","none","unknown","n/a","nothing","-")
                or PENSEE24.search(valeur) or
                hybride and statique24(valeur)):
            continue
        champs[nom] = valeur
    return champs


def programme24(texte, souris, calme, coupe=False):
    if coupe:
        avant, _, derniere = texte.rpartition("\n")
        valides, separateur, _ = derniere.rpartition(";")
        texte = "\n".join((avant,valides if separateur else ""))
    return lire23(dsl24(texte), avec_souris=souris, calme=calme)


class Client24(Client22):
    def appel24(self, messages, *, acteur, profondeur=False, jetons=56):
        corps = {"model":self.modele, "max_tokens":jetons, "temperature":0., "top_p":1., "top_k":1,
                 "chat_template_kwargs":{"enable_thinking":profondeur}, "skip_special_tokens":True,
                 "messages":messages}
        if profondeur:
            corps["custom_params"]={"thinking_budget":220}
            corps["response_format"]=SCHEMA_STRATEGE24
        role = "actor" if acteur else "strategist-deep" if profondeur else "coach"
        requete = Request(self.url, data=json.dumps(corps).encode(),
                          headers={"Content-Type":"application/json","X-GGA-Phase22-Role":role})
        with self.ouvrir(requete, timeout=8. if acteur else 24.) as response:
            choix = json.loads(response.read())["choices"][0]
        return final24(choix["message"]), choix.get("finish_reason")=="length"


class Travail24:
    """One bounded background request. The worker never writes to the agent."""
    def __init__(self):
        self.fil = None
        self.futur = None

    def libre(self):
        return self.futur is None

    def lancer(self, fn, *args, **kwargs):
        if not self.libre():
            return False
        futur = self.futur = Future()

        def run():
            debut = perf_counter()
            try:
                valeur = fn(*args, **kwargs)
            except Exception as exc:
                futur.set_result((None, (perf_counter()-debut)*1000, type(exc).__name__))
            else:
                futur.set_result((valeur, (perf_counter()-debut)*1000, ""))

        self.fil = Thread(target=run, daemon=True)
        self.fil.start()
        return True

    def prendre(self):
        if self.futur is None or not self.futur.done():
            return None
        resultat = self.futur.result()
        self.futur = None
        return resultat


def texte24(texte):
    return {"type":"text","text":texte}


class Bloc24:
    """Append the exact JPEG and DSL of each committed observation, then restart the block."""
    def __init__(self, k=4):
        if k not in (4,5):
            raise ValueError("A visual block holds four or five turns")
        self.k = k
        self.precedents = []
        self.precedent = None
        self.identite = None
        self.serie = 0

    def preparer(self, systeme, contexte, compact, detail=None):
        if contexte != self.identite or len(self.precedents) >= 2*self.k:
            self.invalider()
            self.identite = contexte
        self.precedent = {"role":"user","content":compact}
        courant = self.precedent if detail is None else {
            "role":"user","content":[detail,*(part for part in compact if part["type"]=="text")]
        }
        return [{"role":"system","content":systeme}, *self.precedents, courant]

    def applique(self, commande, compact=None):
        if compact is None:
            compact,self.precedent=self.precedent,None
        if compact is not None and commande:
            self.precedents.extend((compact,{"role":"assistant","content":commande}))

    def invalider(self):
        self.serie += 1
        self.precedents.clear()
        self.precedent = self.identite = None


def direction_exposee24(touches):
    return next(iter(directions)) if len(directions:={k for k in touches if k in VECTEURS24})==1 else None


class Suivi24(Suivi22):
    """Distinguish directional response from background drift on the same visual track."""
    def __init__(self):
        super().__init__()
        self.sens_tour = {}

    def voir(self, scene, touches, t):
        self.sens_tour.clear()
        super().voir(scene,touches,t)

    def ecran(self):
        super().ecran()
        self.sens_tour.clear()

    def _sens(self, piste):
        identite = id(piste)
        if identite in self.sens_tour:
            return self.sens_tour[identite]
        groupes = {}
        for touches, essais in piste["pas"].items():
            cle = direction_exposee24(touches)
            if cle is not None:
                groupes.setdefault(cle,[]).extend(essais)
        repos = piste["pas"].get((),())
        contraste = np.median(repos,axis=0) if len(repos)>=3 else (0.,0.)
        sens = {}
        for cle, valeurs in groupes.items():
            vecteurs = [(x-contraste[0],y-contraste[1]) for x,y in valeurs]
            nets = [(x,y) for x,y in vecteurs if math.hypot(x,y)>=.007]
            if len(nets)<3:
                continue
            directions = Counter(direction22(x,y) for x,y in nets)
            sens_majoritaire, accords = directions.most_common(1)[0]
            if accords<3 or accords<3*(len(nets)-accords):
                continue
            membres=[(x,y) for x,y in nets if direction22(x,y)==sens_majoritaire]
            dx,dy=(median(c) for c in zip(*membres))
            if not repos and len(groupes)<2 and accords<4:
                continue
            sens[cle]=(dx,dy,accords)
        self.sens_tour[identite]=sens
        return sens

    def controles(self):
        if self.avatar is None:
            return ""
        lignes=[]
        for k,(dx,dy,n) in sorted(self._sens(self.avatar).items(),key=lambda x:-x[1][2])[:8]:
            x,y=VECTEURS24[k]
            produit=(dx*x+dy*y)/max(math.hypot(dx,dy),1e-6)
            marque=" [INVERTED]" if produit<=-.8 else " [REMAPPED]" if abs(produit)<.35 else ""
            lignes.append(f"{k}->{direction22(dx,dy).upper()}{marque}")
        return ", ".join(lignes)


class Blocage24:
    def __init__(self):
        self.origine = None
        self.cle = None
        self.t0 = None
        self.directions = Counter()
        self.lus = deque(maxlen=32)

    def voir(self, cle, position, mouvement, t, entrees):
        bouge = (self.origine is not None and position is not None and math.dist(self.origine,position)>.023
                 or position is None and mouvement>.008)
        if cle!=self.cle or bouge:
            self.cle, self.origine, self.t0 = cle, position, None
            self.directions.clear()
            self.lus.extend((e["t"],e["cmd"],e.get("cle")) for e in entrees)
            return
        if self.origine is None:
            self.origine=position
        for e in entrees:
            delta=e.get("change")
            key=(e["t"],e["cmd"],e.get("cle"))
            if delta is None or e.get("cle")!=cle or key in self.lus:
                continue
            self.lus.append(key)
            touches={k for op in e.get("prog",()) for k in op.touches}
            touche=direction_exposee24(touches)
            if touche and delta<.002 and not e.get("score_delta"):
                self.directions[touche]+=1
        if self.ts() and self.t0 is None:
            self.t0=t

    def ts(self):
        return tuple(k for k,n in self.directions.items() if n>=2)


class AgentPhase24(AgentPhase23Final):
    def __init__(self, client=None, *, strategie_profonde=True, memoire_visuelle_blocs=False,
                 controles_causaux=True, contournement=True, continu=True, garde_hybride=True):
        self.strategie_profonde = strategie_profonde
        self.memoire_visuelle_blocs = memoire_visuelle_blocs
        self.controles_causaux = controles_causaux
        self.contournement = contournement
        self.continu = continu
        self.garde_hybride = garde_hybride
        self.job24 = Travail24()
        self.stratege24 = Travail24()
        super().__init__(client or Client24(), micro=False)
        self.coach = self.stratege24

    def _nouvelle(self):
        super()._nouvelle()
        if self.controles_causaux:
            self.suivi = Suivi24()
        self.bloc24 = Bloc24()
        self.blocage24 = Blocage24()
        self.rappel24 = deque(maxlen=32)
        self.echantillon_t24 = -10.
        self.travail_acteur24 = self.travail_coach24 = None
        self.bloque_t24 = -30.
        self.dernier_sonde24 = -1.
        self.sonde_debut24 = None
        self.sondes24 = set()
        self.appliquer_memoire24 = False
        self.attente_bloc24 = None
        self.relacher24 = False
        self.reste24 = 0.
        self.touches_actives24 = ()
        self.profondeur_lancee24 = False
        self.notes24 = ""
        self.p24 = Counter()

    def _fin_de_vie(self, *args, **kwargs):
        ancien=self.suivi
        super()._fin_de_vie(*args,**kwargs)
        if self.suivi is not ancien:
            if self.controles_causaux:
                self.suivi=Suivi24()
            self.bloc24.invalider()
            self.blocage24=Blocage24()
            self.rappel24.clear()
            self.echantillon_t24=-10.
            self.sonde_debut24=None
            self.sondes24.clear()

    def step(self, obs, tools):
        self.reste24 = max(0.,float(getattr(obs,"program_left_s",0.) or 0.))
        return super().step(obs,tools)

    def _epoque24(self):
        return (self.partie,self.vie,self.cle_vue,self.rupture_t,self._inactif22())

    def _hybride24(self):
        return self.avec_souris and bool(self.directions)

    def _blocage_courant24(self, t, cle):
        if not self.contournement or self._inactif22() or self.scene.camera:
            return ()
        avatar=self.suivi.avatar
        position=(avatar["x"],avatar["y"]) if avatar is not None and t-avatar["t"]<.8 else None
        self.blocage24.voir(cle,position,self.scene.delta,t,list(self.journal)[-5:])
        return self.blocage24.ts()

    def _sonder(self,t):
        if not self.controles_causaux:
            return super()._sonder(t)
        if (self._inactif22() or self.avec_souris or self.jeu_t is None or t-self.jeu_t<4.
                or t-self.jeu_t>18. or self.suivi.controles() or self.memoire.record_score()>0
                or self.scene.camera or self.suivi.contact(t) is not None or len(self.suivi.mobiles(t))>3
                or t-self.dernier_sonde24<.32 or not self.job24.libre()):
            return None
        if self.sonde_debut24 is None:
            self.sonde_debut24=t
        if t-self.sonde_debut24>=2.:
            return None
        options=self.directions or list(VECTEURS24)[:4]
        directions_vues={VECTEURS24[k] for k in self.sondes24}
        touche=next((k for k in options if VECTEURS24[k] not in directions_vues
                     and k not in self.risques22 and k.casefold() not in INTERDITES_TEST22),None)
        if touche is None:
            return None
        self.sondes24.add(touche)
        self.dernier_sonde24=t
        self.p24["sondes"]+=1
        return f"hold {touche} 150"

    def _inputs24(self,image,info,t,cle,rapide):
        souris=self.avec_souris
        etat="over" if self.en_game_over else "menu" if self._inactif22() else "playing"
        fixe=self._brief(info)
        systeme=(SOURIS24 if souris else CLAVIER24)+"\n\n"+dsl24(fixe)
        if self.bloc_memoire is None or self.etat_memoire!=etat:
            self.bloc_memoire=self.memoire.playbook(etat,self.plan,ecrire21)
            if self.garde_hybride and self._hybride24():
                self.bloc_memoire="\n".join(ligne for ligne in self.bloc_memoire.splitlines()
                                            if not statique24(ligne))
            if self.notes24:
                note="CONTROLS_NOTE: "+self.notes24
                if len(self.bloc_memoire)+len(note)+1<=800:
                    self.bloc_memoire+="\n"+note
            self.bloc_memoire=dsl24(self.bloc_memoire)
            self.etat_memoire=etat
        controls=self.suivi.controles()
        locaux=self._blocage_courant24(t,cle)
        dyn=[self._temps(info,t),"Recent applied inputs:\n"+dsl24(self._journal_acteur22(4))]
        if controls:
            dyn.append("PROVEN_CONTROLS: "+controls)
            self.p24["invitations_controles"]+=1
            self.p24["invitations_inversions"]+="[INVERTED]" in controls
        if locaux:
            dyn.append("BLOCKED HERE: "+", ".join(locaux)+
                       ". Try a perpendicular free direction, then go around the obstacle.")
        experience=self.memoire.experience
        if experience and t-experience["t"]<=10. and self.suivi.contact(t) is None:
            dyn.append("TEST: "+dsl24(experience["texte"]))
        exploration=self.memoire.carte.exploration(t,self.directions)
        if exploration:
            dyn.append("ROOM HISTORY: "+exploration[:130])
        if rapide:
            dyn.append(HYBRIDE24 if self._hybride24() else "Use one decisive input, or a short coherent combo.")
        elif etat=="playing":
            dyn.append("Use at most three short steps. Observe after rounding a corner or using a resource.")
        vues,cible=self._vues23(image,info,t,False)
        if cible:
            dyn.append(f"Last pointer target: {cible}")
        dyn.append("Your commands:")
        maintenant=vues[-1]
        if not self.memoire_visuelle_blocs:
            if etat=="playing":
                maintenant.thumbnail((768,768),Image.Resampling.BILINEAR)
            images=[self.client._image(maintenant)]
            return [{"role":"system","content":systeme},{"role":"user","content":[
                texte24(self.bloc_memoire),*images,texte24("\n".join(dyn))]}]
        detail=maintenant.copy()
        if etat=="playing":
            detail.thumbnail((768,768),Image.Resampling.BILINEAR)
        mini=maintenant.copy()
        mini.thumbnail((256,256),Image.Resampling.BILINEAR)
        ctx=(self._epoque24(),self.bloc_memoire)
        return self.bloc24.preparer(systeme+"\n\n"+self.bloc_memoire,ctx,
              [self.client._image(mini),texte24("\n".join(dyn))],self.client._image(detail))

    def _tir_mobile24(self,ops,rapide):
        if not (rapide and self.garde_hybride and self._hybride24()):
            return ops
        tenues = [k for k in self.touches_actives24 if k in self.directions]
        if len(tenues)!=1:
            tenues=[]
        ajustees=[]
        for op in ops:
            if op.nom=="tenir" and op.boutons and not set(op.touches).intersection(self.directions):
                touches=tuple(dict.fromkeys((*op.touches,*tenues)))
                op=replace(op,touches=touches,ms=min(op.ms or 250,300))
            ajustees.append(op)
        return ajustees

    def _acteur22(self,image,info,t,refus,cle,vif):
        self.appliquer_memoire24=False
        self.relacher24=False
        rapide=not self._inactif22() and (vif or self.scene.camera or bool(
            self.suivi.autonomes(t,self.preuve_jeu_t22==t)))
        epoque=self._epoque24()
        danger=self.suivi.contact(t)
        menace=danger is not None and danger<.35
        termine=self.job24.prendre()
        if self.travail_acteur24 is None:
            termine=None
        if termine is not None:
            (envoye, depart, etait_rapide), self.travail_acteur24 = self.travail_acteur24,None
            if envoye!=epoque or t-depart>1.4 or refus or (menace and t-depart>.4):
                self.bloc24.invalider()
                self.p24["reponses_perimees"]+=1
                self.relacher24=(envoye!=epoque or menace) and self.reste24>0
                if self.relacher24:
                    return "wait 50"
                termine=None
            else:
                rapide=etait_rapide or rapide
        if termine is None:
            if not self.job24.libre():
                if (self.travail_acteur24 is not None and self.reste24>0 and
                        (self.travail_acteur24[0]!=epoque or menace)):
                    self.relacher24=True
                    return "wait 50"
                self.p24["continuites"]+=1
                return None
            messages=self._inputs24(image,info,t,cle,rapide)
            self.p24["appels_acteur"]+=1
            if rapide and self.continu:
                self.travail_acteur24=(epoque,t,rapide)
                self.job24.lancer(self.client.appel24,messages,acteur=True,jetons=56)
                return None
            debut=perf_counter()
            try:
                reponse=self.client.appel24(messages,acteur=True,jetons=56)
                termine=(reponse,(perf_counter()-debut)*1000,"")
            except Exception as exc:
                termine=(None,(perf_counter()-debut)*1000,type(exc).__name__)
        resultat,latence,erreur=termine
        if erreur:
            self.statistiques["erreurs_inference"]+=1
            self.p24["erreurs_acteur"]+=1
            self.bloc24.invalider()
            return None
        reponse,coupe=resultat
        self.latences_inference_ms.append(latence)
        self.latences_acteur22.append(latence)
        self.statistiques["reponses"]+=1
        self.statistiques["reponse_vide"]+=not reponse.strip()
        self.statistiques["coupes22"]+=coupe
        ops=programme24(reponse,self.avec_souris,not rapide,coupe)
        ops=self._tir_mobile24(ops,rapide)
        self.p24["aim_valides"]+=sum(o.nom=="viser" for o in ops if re.search(r"\baim\b",reponse,re.I))
        self.p24["aim_proposes"]+=len(re.findall(r"\baim\b",reponse,re.I))
        self.appliquer_memoire24=bool(ops) and self.memoire_visuelle_blocs
        self.rapide24=rapide
        if not ops:
            self.bloc24.invalider()
        return ecrire21(ops)

    def _intervalle22(self,obs,t,retour):
        held=getattr(obs,"held",None) or {}
        self.touches_actives24=tuple(held.get("keys") or ())
        tourne,touches,applique=super()._intervalle22(obs,t,retour)
        if self.appliquer_memoire24 and self.suivant:
            commande=self.suivant["cmd"]
            frame=retour.get("frame")
            accepte=(retour.get("ok",True) and retour.get("accepted",True)
                      and not retour.get("dropped") and not retour.get("notice") and isinstance(frame,int))
            if accepte and self.bloc24.precedent is not None:
                self.attente_bloc24=(frame,dsl24(commande),self.bloc24.precedent,self.bloc24.serie)
                self.bloc24.precedent=None
            else:
                self.bloc24.invalider()
            self.appliquer_memoire24=False
        if self.attente_bloc24 is not None:
            frame,commande,compact,serie=self.attente_bloc24
            if serie!=self.bloc24.serie:
                self.attente_bloc24=None
            elif frame <= (getattr(obs,"frame",0) or 0):
                self.bloc24.applique(commande,compact)
                self.attente_bloc24=None
        # Compound holds can contain jump/fire or a modifier. Causal attribution uses the single direction.
        if self.controles_causaux and touches is not None and len(touches)>1:
            direction=direction_exposee24(touches)
            touches=(direction,) if direction else None
        return tourne,touches,applique

    def _envoyer(self,ops,mode,largeur,hauteur,t,cle,*,reflexion=False):
        if self.relacher24:
            self.relacher24=False
            self.appliquer_memoire24=False
            self.bloc24.invalider()
            self.engage_fin=-1.
            return Action("wait",{"duration_ms":50,"release_inputs":True},{"phase24":"urgence"})
        maintien=bool(ops and ops[-1].nom=="tenir" and
                     (not self._hybride24() or not ops[-1].boutons or set(ops[-1].touches)&set(self.directions)))
        if self.continu and mode=="acteur" and getattr(self,"rapide24",False) and maintien:
            latence=median(self.latences_acteur22) if self.latences_acteur22 else 260.
            horizon=max(200,min(350,round(latence+65.)))
            ops=[*ops[:-1],replace(ops[-1],ms=horizon)]
        action=super()._envoyer(ops,mode,largeur,hauteur,t,cle,reflexion=reflexion)
        if (self.continu and mode=="acteur" and getattr(self,"rapide24",False)
                and maintien and action.tool=="sequence"):
            # A bounded tail bridges model latency plus the SDK grid. Replacing the sequence still releases inputs.
            steps=action.params["steps"]
            if len(steps)>=2 and steps[-1]["duration_frames"]==0:
                steps[-2]["duration_frames"]+=5
                self.p24["maintiens_prolonges"]+=1
        return action

    def _raison24(self,t):
        if self.autopsie is not None:
            return "mort"
        if not self.profondeur_lancee24 and t>=10.:
            return "demarrage"
        dernier_gain=max(self.memoire.score_hausse_t or 0., self.memoire.carte.nouveau_t or 0.,
                         self.jeu_t or 0., self.mort_t)
        bloc=self.blocage24.t0
        if ((t-dernier_gain>=20. or bloc is not None and t-bloc>=15.) and
                t-self.bloque_t24>=35. and (self.coach_t is None or t-self.coach_t>=8.)):
            return "stagnation"
        if self.coach_t is not None and t-self.coach_t>=55.:
            return "veille"
        return ""

    def _coacher_messages24(self,info,t,raison):
        rules=STRATEGE24+("\n"+HYBRIDE24 if self.garde_hybride and self._hybride24() else "")
        if self.strategie_profonde and raison!="veille":
            rules=rules.replace("one short line per field:","one JSON string per field:")
            rules += "\nThe final answer is the JSON object alone. Use none for fields with no evidence."
        contexte=[self._brief(info),self._temps(info,t),"Previous plan: "+self.plan,
                  "Reason: "+raison,"Earlier inputs and effects:\n"+self._journal_acteur22(8)]
        controles=self.suivi.controles()
        if controles:
            contexte.append("Observed controls: "+controles)
        locaux=self.blocage24.ts()
        if locaux:
            contexte.append("Blocked at this position: "+", ".join(locaux))
        if not self.memoire.autorise_test(t):
            contexte.append("TEST must be none on this turn.")
        elif self.memoire.tests:
            contexte.append("Previously tried: "+" | ".join(list(self.memoire.tests)[-5:])[:200])
        if raison=="mort":
            vues=self._vues_coach22(t,self.autopsie)
        elif raison=="stagnation" and self.rappel24:
            avant=min(self.rappel24,key=lambda a:abs(t-a[0]-20.))
            with Image.open(io.BytesIO(avant[1])) as source:
                historique=self._vue(source.convert("RGB"),512,grille=False)
            with Image.open(io.BytesIO(self.images[-1][1])) as source:
                actuelle=self._vue(source.convert("RGB"),768,grille=False)
            vues=[(avant[0],historique),(t,actuelle)]
        else:
            vues=self._vues_coach22(t,leger=True,grand=self._inactif22())
        images=[self.client._image(vue) for _,vue in vues]
        contexte.append("Images from oldest to newest, NOW last.")
        return [{"role":"system","content":rules},{"role":"user","content":[
            texte24(dsl24("\n".join(contexte))),*images]}]

    def _conseiller22(self,info,t,delta,refus,cle,*,recevoir=True):
        if recevoir and self.images and t-self.echantillon_t24>=1.:
            # Keep sparse JPEGs only. Twenty seconds remain available even with 5 Hz observations.
            self.rappel24.append(self.images[-1])
            self.echantillon_t24=t
        termine=self.stratege24.prendre() if recevoir else None
        if self.travail_coach24 is None:
            termine=None
        if termine is not None:
            resultat,duree,err=termine
            epoque,lancement,raison=self.travail_coach24
            self.travail_coach24=None
            self.latences_coach_ms.append(duree)
            if err:
                self.p24["erreurs_stratege"]+=1
            elif epoque[:2]!=self._epoque24()[:2] or (raison!="mort" and epoque[2:]!=self._epoque24()[2:]):
                self.p24["conseils_perimes"]+=1
            elif t-lancement<=24.:
                self.statistiques["coach_reponses"]+=1
                self._noter24(resultat[0],t,lancement,cle,raison)
        if not self.images or not self.stratege24.libre():
            return
        raison=self._raison24(t)
        if not raison:
            return
        danger=self.suivi.contact(t)
        if raison!="mort" and danger is not None and danger<1.2:
            return
        msgs=self._coacher_messages24(info,t,raison)
        profond=self.strategie_profonde and raison!="veille"
        self.travail_coach24=(self._epoque24(),t,raison)
        self.stratege24.lancer(self.client.appel24,msgs,acteur=False,profondeur=profond,jetons=480 if profond else 160)
        self.profondeur_lancee24=True
        self.coach_t=t
        self.ecran_coach=(self.ecran_vu,cle)
        self.p24["stratege_"+raison]+=1
        if profond:
            self.p24["stratege_profonds"]+=1
        if raison=="mort":
            self.autopsie=None
            self.vues_autopsie=()
        elif raison=="stagnation":
            self.bloque_t24=t

    def _noter24(self,texte,t,quand,cle,raison):
        filtre=champs24(texte,hybride=self.garde_hybride and self._hybride24())
        if not filtre:
            self.p24["sorties_stratege_sans_champ"]+=1
            return
        self.p24["sorties_stratege"]+=1
        if "CONTROLS_NOTE" in filtre:
            self.notes24=filtre.pop("CONTROLS_NOTE")[:100]
        if "SCORING" in filtre:
            filtre["MECHANIC"]="Scoring: "+filtre.pop("SCORING")[:125]
        if "TEST" in filtre:
            commande, separateur, effet=filtre["TEST"].partition("=>")
            ops=programme24(commande,self.avec_souris,False)
            if not (separateur and effet.strip() and ops and sum(map(_cout23,ops))<=800
                    and self.memoire.autorise_test(t)):
                del filtre["TEST"]
            else:
                filtre["TEST"]=f"{ecrire21(ops)} => {effet.strip()}"
        if "NEVER_DO" in filtre:
            raison_mort=filtre.pop("NEVER_DO")
            if raison=="mort":
                filtre["DIED"]=raison_mort
        if raison=="stagnation" and "PLAN" in filtre:
            ancien=re.sub(r"\W+"," ",self.plan.casefold()).strip()
            nouveau=re.sub(r"\W+"," ",filtre["PLAN"].casefold()).strip()
            if ancien==nouveau:
                del filtre["PLAN"]
                self.p24["plans_redondants"]+=1
        super()._noter22("\n".join(f"{k}: {v}" for k,v in filtre.items()),t,quand,cle,autopsie=raison=="mort")

    def bilan22(self,t=None):
        return {**super().bilan22(t),"phase24":dict(self.p24),
                "blocage24":list(self.blocage24.ts()),"jeu_t":self.jeu_t}
