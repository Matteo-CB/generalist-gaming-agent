"""Independent gameplay loop with one in-flight actor and one strategist."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import replace
from io import BytesIO
from math import hypot
from statistics import median
from threading import Thread
from time import perf_counter
from urllib.request import Request, urlopen
import json
import re

from PIL import Image
from gga.protocol import Action

from agent.phase21 import (
    MODELE21, URL21, VERBES21, Ecran21, candidats21, compiler21, lire21, ecrire21, touche21,
)
from agent.perception25 import CARDINALES25, ControleurAxes25, Perception25, Scene25, axe25, image25
from agent.memoire25 import CarteSalles25, FileRoute25, Memoire25, MemoireGrille25, champs25, reponse_finale25


CLAVIER_VIF25 = (
    "Commands: tap KEY [N]; hold KEY[+KEY] [MS]; wait MS. Semicolons separate steps. "
    "A final hold without MS persists through the next decision. "
    "Prefer one open hold for continuous movement in real time; use explicit timing for jumps and transitions. Time jumps or abilities with key combos."
)
SOURIS_VIF25 = (
    "Pointer commands (0..999 per axis): click X Y; rclick X Y; clicks X Y N; drag X Y X2 Y2; "
    "scroll X Y DY; aim X Y. aim X Y moves ONLY the mouse cursor, NEVER the character. "
    "Use keys to walk. For simultaneous movement and fire use hold KEY+Mouse X Y [MS]. "
    "Use the grid and open crosshair to aim and check your last target."
)
ACTEUR25 = (
    "Play the browser game from the images, the controls and the objective. Read the actual screen. "
    "Maximize progress through the mechanics that score. Output one short line with at most three commands. "
    "Do not repeat full commands or add waits between inputs. No prose or planning in this reply. "
    "For menus use the visible start/retry control or a named key. If TEST is timely and safe, try it once. "
    "Changes describe what was visible, not which sprite you necessarily moved."
)
STRATEGE25 = (
    "Read the visible scene and identify the earliest prerequisite that actually prevents progress. "
    "Compare THEN and NOW if provided. If stuck, identify a different immediate action and outcome to verify. "
    "When controls are unclear, propose one short isolated legal input, then inspect the player. Never infer "
    "an axis from camera motion, gravity or autonomous objects. Avoid long stationary fire when moving is possible. "
    "After thinking, begin immediately with one line per field in this order: STATE, HUD, PHASE, PLAN, "
    "then optional TEST, SCORING, NEVER_DO. STATE is menu, playing or over. "
    "HUD quotes only readable values; write score=N only if visible. "
    "SCORING explains the observed scoring mechanic. PHASE gives one immediate verifiable prerequisite and goal. "
    "NEVER_DO is a confirmed harmful action. PLAN states the next executable step and how to verify it. "
    "Keep PLAN within 260 characters and omit it when unverified. "
    "TEST is a short DSL action at most 800 ms followed by => and the expected result, or none. "
    "Write concise finished sentences and omit uncertain fields. Pointer verb is aim X Y, which only moves the cursor."
)
ROUTE25 = (
    "Find the next passage, object or prerequisite from the image. Use local walls and visited neighbors "
    "to choose a different route when blocked. Analyze collision and push ordering before you act. "
    "Finish with one line ROUTE: followed by 3 to 8 semicolon-separated single taps, each tap KEY. "
    "Use only 1 or 2 steps for an adjacent hazard. No other command may appear on the ROUTE line."
)
POINTEUR25 = re.compile(r"\b(?:mouse|cursor|pointer|click|drag|aim|scroll|touchscreen)\b", re.I)
TOUCHE_BRIEF25 = re.compile(r"\b(?:Arrow(?:Up|Down|Left|Right)|WASD|arrows?|Space|Enter|[wasd])\b", re.I)
TIR_IMMOBILE25 = re.compile(r"\bhold[ \t]+(?:mouse|lmb|rmb)\s+\d+\s+\d+(?:\s+(\d+))?", re.I)


def commandes25(texte, souris, *, route=False, coupe=False):
    if coupe:
        if route:
            return []
        lignes=texte.splitlines()
        if lignes and not texte.endswith("\n"):
            lignes[-1]=lignes[-1].rpartition(";")[0]
    else:
        lignes=texte.splitlines()
    for line in lignes:
        ligne = line.strip().strip(chr(96)).strip()
        match = re.match(r"^(?:(ACT|CMD|ROUTE):\s*)?(.+)$", ligne, re.I)
        if not match:
            continue
        nom, chaine = match.groups()
        if route:
            if (nom or "").upper() != "ROUTE":
                continue
            parties = chaine.split(";")
            if not 1 <= len(parties) <= 8:
                continue
            touches = [re.fullmatch(r"\s*(?:tap\s+)?([\w]+)\s*", p, re.I) for p in parties]
            noms = [touche21(m[1]) if m else None for m in touches]
            if any(k is None for k in noms):
                continue
            return lire21(";".join(f"tap {k}" for k in noms))
        if (nom or "").upper() == "ROUTE":
            continue
        chaine = ";".join(chaine.split(";")[:3])
        parties = [p.split() for p in chaine.split(";")]
        if not parties or any(not p or p[0].lower() not in VERBES21 for p in parties):
            continue
        ops = lire21(chaine)
        if len(ops) == len(parties) and (souris or all(not (x.xy or x.boutons) for x in ops)):
            return ops
    return []


def duree25(ops):
    return sum(op.ms if op.ms is not None else
               150*op.n if op.nom == "appui" else 100*op.n if op.nom == "clics" else
               150 if op.nom == "clic" else 800
               for op in ops)


class Client25:
    def __init__(self, *, url=URL21, modele=MODELE21, ouvrir=urlopen):
        self.url, self.modele, self.ouvrir = url, modele, ouvrir

    def demander(self, messages, role, t, *, ancienne=None, profond=False):
        sortie, budget = (460, 300) if role == "route" else (420, 200) if profond else (
            (200, 0) if role == "coach" else (56, 0))
        data = {"model": self.modele, "messages": messages, "max_tokens": sortie, "temperature": 0.0,
                "top_p": 1.0, "top_k": 1, "skip_special_tokens": True,
                "chat_template_kwargs": {"enable_thinking": bool(budget)}}
        if budget:
            data["custom_params"] = {"thinking_budget": budget}
        headers = {"Content-Type": "application/json", "X-GGA-Phase22-Role": role, "X-GGA-Observation-Time": str(t)}
        if ancienne is not None:
            headers["X-GGA-View-Delta"] = str(ancienne)
        req = Request(self.url, data=json.dumps(data).encode(), headers=headers)
        with self.ouvrir(req, timeout=16. if budget else 5.) as response:
            choix = json.loads(response.read())["choices"][0]
        return reponse_finale25(choix["message"]), choix.get("finish_reason") == "length"


class Requete25:
    """Hold only one result per slot. Workers never write episode state."""
    def __init__(self):
        self.fil = self.future = self.contexte = None

    def lancer(self, contexte, appel, *args, **kwargs):
        self.contexte = contexte
        future = self.future = Future()

        def run():
            debut = perf_counter()
            try:
                reponse = appel(*args, **kwargs)
            except Exception:
                reponse = None
            future.set_result((reponse, (perf_counter()-debut)*1000))

        self.fil = Thread(target=run, daemon=True)
        self.fil.start()

    def prendre(self):
        if self.future is None or not self.future.done():
            return None
        resultat = self.contexte, *self.future.result()
        self.future = self.contexte = None
        return resultat


def texte25(texte):
    return {"type": "text", "text": texte}


def jpeg25(image):
    from base64 import b64encode
    fichier = BytesIO()
    image.save(fichier, "JPEG", quality=78)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
            b64encode(fichier.getvalue()).decode("ascii")}}


def signature_essai25(ops):
    return tuple((o.nom,o.touches,o.xy,o.xy2,o.boutons,o.n,o.texte) for o in ops)


def portes_direction25(op):
    return set(op.touches).intersection(CARDINALES25) if op.nom=="tenir" else set()


def continuites25(ops):
    programme=list(ops)
    taps=0
    for i in range(1,len(ops)-1):
        avant,tap,apres=ops[i-1:i+2]
        if (portes_direction25(avant) and avant.touches==apres.touches and apres.nom=="tenir"
                and avant.boutons==apres.boutons and tap.nom=="appui" and tap.n==1
                and not set(tap.touches).intersection(avant.touches)):
            programme[i]=replace(avant,touches=tuple(dict.fromkeys((*avant.touches,*tap.touches))),xy=None,ms=100)
            taps+=1
    fin=ops[-1]
    direction=portes_direction25(fin)
    if (len(ops)>1 and direction and len(direction)==len(fin.touches) and fin.ms is not None
            and 50<=fin.ms<=400 and any(portes_direction25(o)==direction and o.boutons==fin.boutons
                                        for o in ops[:-1])):
        # Keep the explicit step exactly as given. Bridge the next inference with its same directional state.
        programme.append(replace(fin,ms=None,xy=None))
    return programme,taps


def suite_taps25(ops):
    return bool(ops) and all(op.nom=="appui" and op.touches[0] in CARDINALES25 for op in ops)


def touche_simple25(ops):
    if len(ops) == 1 and len(ops[0].touches) == 1 and not ops[0].boutons and ops[0].n == 1:
        return ops[0].touches[0]
    return None


class AgentPhase25:
    def __init__(self, client=None, *, mode_reflechi25=True, pipeline_continu25=True):
        self.client = client or Client25()
        self.mode_reflechi25, self.pipeline_continu25 = mode_reflechi25, pipeline_continu25
        self.job25, self.coach = Requete25(), Requete25()
        self.index_partie = 0
        self.statistiques = Counter()
        self.dernier_t = None
        self._reset()

    def _reset(self):
        self.perception, self.scene, self.axes = Perception25(), Scene25(), ControleurAxes25()
        self.memoire, self.grille, self.carte, self.route = Memoire25(), MemoireGrille25(), CarteSalles25(), FileRoute25()
        self.journal, self.images = deque(maxlen=32), deque(maxlen=12)
        self.vues_coach = deque(maxlen=24)
        self.latences = deque(maxlen=24)
        self.etat, self.epoque = "menu", 0
        self.ecran_menu, self.fin_vie = None, False
        self.autopsie = ()
        self.coach_t, self.prochain_blocage = -50., 22.
        self.derniere_vue_coach = -10.
        self.avec_souris, self.directions, self.fixe = False, (), ""
        self.reserve, self.point, self.cible, self.t_cible = [], None, None, -10.
        self.dernier_danger = False
        self.dernier_ops, self.derniere_entree, self.t_envoi = [], None, -10.
        self.maintien_actif = None
        self.repos_t, self.repos_n, self.autonome_jusque = None, 0, -1.
        self.camera_jusque, self.vertical_jusque, self.prochain_route = -1., -1., 0.
        self.continu_jusque, self.depart_motion, self.evidence_continue = -1., None, 0
        self.t_mouvement_discret = -1.
        self.position_recent, self.dernier_reseau = None, None
        self.menu_echecs = Counter()
        self.menu_correctifs = Counter()
        self.causes_episode = Counter()
        self.dernier_score = None
        self.signature_test = ()
        self.tests_tentes = deque(maxlen=16)

    def _compter(self, champ, n=1):
        self.causes_episode[champ] += n
        self.statistiques[champ] += n

    def _configurer(self, info, image):
        controles = " ".join(str(info.get("controls") or "").split())[:1100]
        objectif = " ".join(str(info.get("description") or "").split())[:1100]
        self.avec_souris = bool(POINTEUR25.search(controles))
        touches = {touche21(k[0]) for k in TOUCHE_BRIEF25.finditer(controles)}
        if re.search(r"\b(?:arrows?|arrow keys)\b", controles, re.I):
            touches.update(k for k in CARDINALES25 if k.startswith("Arrow"))
        if re.search(r"\bWASD\b", controles, re.I):
            touches.update("wasd")
        self.directions = tuple(k for k in CARDINALES25 if k in touches)
        self.fixe = "\n".join(filter(None, (ACTEUR25, CLAVIER_VIF25, SOURIS_VIF25 if self.avec_souris else "",
                                            f"GOAL: {objectif}", f"CONTROLS: {controles}")))
        self.reserve = [op for texte in candidats21(controles) for op in commandes25(texte, self.avec_souris)][:8]
        self.ecran_menu = Ecran21(image)

    def _invalider(self, *, nouvel_espace=False):
        self.epoque += 1
        self.route.abandonner()
        self.dernier_reseau = None
        if nouvel_espace:
            self.grille = MemoireGrille25()
            self.axes = ControleurAxes25()
            self.position_recent = None
            self.cible = None

    def _etat(self, etat, t, image):
        if etat == self.etat:
            return
        if etat == "over" and not self.fin_vie:
            self.fin_vie = True
            for age in (1.6, .8, .2):
                if self.images:
                    self.autopsie += (min(self.images, key=lambda x: abs(t-x[0]-age))[1],)
            self._compter("morts")
        elif etat == "playing":
            self.fin_vie = False
        self.etat = etat
        self.ecran_menu = None if etat == "playing" else Ecran21(image)
        self.menu_echecs.clear()
        self.menu_correctifs.clear()
        self._invalider(nouvel_espace=True)

    def _boucle25(self,t):
        if self.etat!="playing":
            return ""
        observes=[e for e in list(self.journal)[-8:] if e["scene"] is not None and e["epoque"]==self.epoque]
        if len(observes)<4:
            return ""
        mini=observes[-4:]
        commandes=Counter(e["cmd"] for e in observes)
        if all(e["scene"].playfield_cells==0 for e in mini) and len({e["cmd"] for e in mini})<=2:
            return "Recent repeated inputs did not change the playfield. Try a different legal action."
        cmd,n=commandes.most_common(1)[0]
        if (n>=5 and ";" in cmd and self.memoire.score is not None
                and t-max(self.memoire.gain_t,self.carte.nouveau_t)>=22.):
            return "The same sequence has not advanced score or room. Change its first action and check the next frame."
        return ""

    def _messages(self, image, t, role, *, raison="", danger=False):
        texte = self.fixe if role != "coach" else "\n".join(filter(None, (STRATEGE25, CLAVIER_VIF25,
            SOURIS_VIF25 if self.avec_souris else "", "GOAL: "+self.fixe.split("\nGOAL: ",1)[-1])))
        messages = [{"role": "system", "content": texte},
                    {"role": "user", "content": [texte25("PLAYBOOK\n"+self.memoire.playbook())]}]
        journal = "\n".join(f"{e['cmd']} -> {e['scene'].effet()}" for e in list(self.journal)[-4:] if e["scene"])
        dyn = [f"STATE: {self.etat}", f"RECENT INPUTS:\n{journal or '(none)'}"]
        controles = self.axes.texte(t)
        if controles:
            dyn.append("PROVEN_CONTROLS: "+controles)
        carte = "" if t <= self.camera_jusque else self.carte.texte()
        if carte:
            dyn.append(carte)
        if self.etat != "playing" and self.menu_echecs:
            dyn.append("Repeated ineffective menu targets: "+", ".join(
                f"{x},{y}" for (x,y), n in self.menu_echecs.items() if n >= 2))
        if role == "actor" and self.etat=="playing" and t>max(self.autonome_jusque,self.camera_jusque,self.continu_jusque):
            dyn.append("On a still scene, prefer one tap to test a grid step. Use a hold if there is continuous movement.")
        if not danger:
            rappel=self._boucle25(t)
            if rappel:
                dyn.append("STALL: "+rappel)
                self._compter("alertes_repetition")
        if role == "route":
            dyn.extend((self.grille.texte(self.directions), ROUTE25))
        elif role == "actor" and self.repos_n>=2 and not self._temps_reel(t) and self.grille.murs and not danger:
            dyn.append(self.grille.texte(self.directions))
        elif role == "coach":
            dyn.append("Strategic review: "+raison)
        elif danger:
            dyn.append("Immediate contact risk. Dodge first.")

        images, ancienne = [], None
        if role == "coach" and raison == "mort":
            for vue in self.autopsie:
                images.append(jpeg25(image25(vue, 512)))
        elif role == "coach" and raison == "stagnation" and self.vues_coach:
            _, vue = min(self.vues_coach, key=lambda item: abs(t-item[0]-20.))
            images.append(jpeg25(image25(vue, 512)))
        elif (role == "actor" and self.etat == "playing" and t <= max(self.autonome_jusque,self.camera_jusque)
              and self._latence() <= .36):
            candidats = [(quand, vue) for quand, vue in self.images if .28 <= t-quand <= .72]
            if candidats:
                quand, vue = min(candidats, key=lambda item: abs(t-item[0]-.45))
                ancienne = t-quand
                images.append(jpeg25(image25(vue, 256)))
                self._compter("deux_vues")
        cote = 768 if role == "actor" and self.etat == "playing" else 1024
        cible = self.cible if t-self.t_cible <= 3. else None
        images.append(jpeg25(image25(image,cote,souris=self.avec_souris,cible=cible)))
        messages[-1]["content"].extend([*images,texte25("\n".join(dyn) +
            ("\nYour commands:" if role=="actor" else ""))])
        return messages, ancienne

    def _latence(self):
        return median(self.latences)/1000. if self.latences else .28

    def _lancer(self, job, image, t, role, *, raison="", danger=False):
        messages, ancienne = self._messages(image,t,role,raison=raison,danger=danger)
        self._compter(role+"_appels")
        job.lancer((self.index_partie,self.epoque,t,role), self.client.demander, messages,role,t,
                   ancienne=ancienne,profond=role=="coach" and raison!="veille")

    def _traiter_coach(self, image, t):
        fini = self.coach.prendre()
        if fini is not None:
            contexte, resultat, _ = fini
            if contexte[:2] == (self.index_partie, self.epoque) and resultat:
                sortie, coupe = resultat
                self._compter("stratege_coupes", int(coupe))
                if coupe:
                    sortie = sortie.rpartition("\n")[0]
                champs = champs25(sortie)
                if self.avec_souris and self.directions:
                    champs = {k:v for k,v in champs.items() if not any(
                        not m[1] or int(m[1]) >= 400 for m in TIR_IMMOBILE25.finditer(v))}
                essai = champs.get("TEST","").split("=>")
                signature=()
                if len(essai)==2 and (ops:=commandes25(essai[0].strip(),self.avec_souris)) and duree25(ops)<=800:
                    signature=signature_essai25(ops)
                if signature and signature not in self.tests_tentes:
                    self.signature_test=signature
                else:
                    champs.pop("TEST",None)
                    if "TEST" in sortie:
                        self.memoire.champs.pop("TEST",None)
                        self.signature_test=()
                self.memoire.integrer(champs,t)
                self._compter("stratege_utiles",bool(champs))
                self._compter("plans_stratege", "PLAN" in champs)
                if champs.get("STATE") in {"menu","over"} and self.scene.playfield_cells <= 16:
                    self._etat(champs["STATE"],t,image)
                elif champs.get("STATE") == "playing" and self.etat != "playing" and self.ecran_menu is not None:
                    if Ecran21(image).montre(self.ecran_menu)<.80:
                        self._etat("playing",t,image)
        if self.coach.future is not None:
            return
        raison = ""
        if self.autopsie:
            raison = "mort"
        elif self.coach_t < 0 and t >= 8.:
            raison = "demarrage"
        elif self.etat == "playing" and t >= max(self.prochain_blocage,
                max(self.memoire.gain_t,self.carte.nouveau_t)+22.):
            raison = "stagnation"
        elif self.coach_t >= 0 and t-self.coach_t>=50.:
            raison = "veille"
        if raison:
            self._lancer(self.coach,image,t,"coach",raison=raison)
            self.autopsie = ()
            self.coach_t, self.prochain_blocage = t, t+22.

    def _percevoir(self, obs, image, t):
        held = getattr(obs,"held",None) or {}
        retour = getattr(obs,"last_action",None) or {}
        reste = max(0., float(getattr(obs,"program_left_s",0.) or 0.))
        repos = not (held.get("keys") or held.get("buttons") or reste) and t-self.t_envoi>=.38
        scene = self.scene = self.perception.voir(image,repos=repos)
        touche = touche_simple25(self.dernier_ops)
        if any(isinstance(x,dict) and x.get("code") in ("reload","relaunch") for x in retour.get("dropped") or ()):
            if self.etat != "over":
                self._etat("over",t,image)
        if self.derniere_entree is not None and t-self.t_envoi>=.19:
            if not retour.get("ok",True):
                self.derniere_entree = None
            elif (scene.connue and self.derniere_entree["scene"] is None
                  or self.derniere_entree["scene"] and (scene.playfield_cells,scene.hud_cells)>
                     (self.derniere_entree["scene"].playfield_cells,self.derniere_entree["scene"].hud_cells)):
                self.derniere_entree["scene"] = scene
        if scene.camera:
            self.camera_jusque=t+1.2
            self.continu_jusque=t+12.
        if self.etat=="playing" and t-self.t_envoi>=.18 and self.derniere_entree:
            bouge=scene.connue and 1<=scene.playfield_cells<=200
            if (bouge and not scene.camera and suite_taps25(self.dernier_ops)
                    and t-self.t_envoi<=.4+duree25(self.dernier_ops)/1000.):
                self.t_mouvement_discret=t
            if bouge and any(op.nom=="tenir" for op in self.dernier_ops) and (held.get("keys") or held.get("buttons")):
                if self.depart_motion!=self.t_envoi:
                    self.depart_motion,self.evidence_continue=self.t_envoi,0
                self.evidence_continue+=1
                if self.evidence_continue>=2:
                    self.continu_jusque=t+12.
                    if len(scene.mouvements)>1:
                        self.autonome_jusque=t+1.2
        if repos and scene.connue:
            if scene.playfield_cells>=2:
                self.autonome_jusque=t+1.0
                self.repos_n=0
                if scene.isole and axe25(*scene.isole.vecteur) in {(0,1),(0,-1)}:
                    self.vertical_jusque=t+3.
            elif not scene.playfield_cells:
                if self.repos_t is None or t-self.repos_t>=.16:
                    self.repos_n=min(4,self.repos_n+1)
                    self.repos_t=t
        score_monte = t-self.memoire.gain_t<=2. and self.memoire.gain_t>0.
        preuve_touche = touche if t-self.t_envoi<=.38 and not repos and retour.get("ok",True) else None
        if preuve_touche and scene.isole:
            self.position_recent = (t,scene.isole.arrivee)
        if self.etat=="playing":
            self.axes.voir(t,preuve_touche,scene,autonome=t<=self.autonome_jusque or t<=self.camera_jusque,
                          gravite=t<=self.vertical_jusque,score_monte=score_monte,repos=repos)
        if (self.etat in {"menu","over"} and scene.playfield_cells>=2 and self.ecran_menu is not None
                and Ecran21(image).montre(self.ecran_menu)<.72):
            self._etat("playing",t,image)
            self.carte.enregistrer(image,None,t)
        elif self.etat=="menu" and t>=2. and 1<=scene.playfield_cells<=16 and not repos and scene.isole:
            self._etat("playing",t,image)
            self.carte.enregistrer(image,None,t)
        if self.etat=="playing" and scene.playfield_cells>=250 and t>self.camera_jusque:
            self.carte.enregistrer(image,touche,t)
        return reste, held

    def _danger(self,t):
        if self.position_recent is None or self.scene.camera or len(self.scene.mouvements)<2:
            return False
        quand, avatar = self.position_recent
        if t-quand>.6:
            return False
        for mobile in self.scene.mouvements:
            trajet = hypot(*mobile.vecteur)
            distance = hypot(*(x-y for x,y in zip(avatar,mobile.arrivee)))
            avant = hypot(*(x-y for x,y in zip(avatar,mobile.depart)))
            if .016<distance<.12 and distance<avant and trajet>.005 and .2*distance/trajet<.35:
                return True
        return False

    def _clic_menu(self, ops):
        if self.etat=="playing" or len(ops)!=1 or ops[0].nom!="clic":
            return ops
        op = ops[0]
        if self.menu_echecs[op.xy]<2:
            return ops
        for dx,dy in ((0,-25),(25,0),(0,25),(-25,0)):
            cible = (max(0,min(999,op.xy[0]+dx)), max(0,min(999,op.xy[1]+dy)))
            if not self.menu_correctifs[cible]:
                self.menu_correctifs[cible]+=1
                self._compter("clics_deplaces")
                return [replace(op,xy=cible)]
        for alternative in self.reserve:
            if alternative.nom=="appui" and not self.menu_correctifs[alternative.touches]:
                self.menu_correctifs[alternative.touches]+=1
                return [alternative]
        return ops

    def _temps_reel(self,t):
        return self.etat=="playing" and t<=max(self.autonome_jusque,self.camera_jusque,self.continu_jusque)

    def _reste_utile(self,obs,reste,t):
        if (not self._temps_reel(t) or len(self.dernier_ops)<2 or self.dernier_ops[-1].nom!="attendre"
                or not any(o.nom=="tenir" for o in self.dernier_ops)):
            return reste
        programme=getattr(obs,"program",None)
        frame=getattr(obs,"frame",None)
        if not programme or frame is None:
            return reste
        fins=[s["end_frame"] for s in programme if (s.get("keys") or s.get("buttons")) and "end_frame" in s]
        fps=(getattr(obs,"info",None) or {}).get("fps") or 20
        return min(reste,max(0.,(max(fins,default=frame)-frame)/fps))

    def _envoyer(self, ops, obs, image, t, role):
        if role!="route":
            ops=self._clic_menu(ops)
        info = getattr(obs,"info",None) or {}
        w,h = info.get("width") or image.width, info.get("height") or image.height
        programme=ops
        self.maintien_actif=None
        if self._temps_reel(t) and len(ops)>=2:
            programme,taps=continuites25(ops)
            self._compter("taps_encadres_en_continu",taps)
            self._compter("relais_direction_compose",len(programme)>len(ops))
            maintien,tap=ops[-2:]
            if (maintien.nom=="tenir" and maintien.ms is None and tap.nom=="appui" and tap.n==1
                    and set(maintien.touches).intersection(CARDINALES25) and not set(tap.touches).intersection(maintien.touches)):
                touche=tuple(dict.fromkeys((*maintien.touches,*tap.touches)))
                programme=[*ops[:-1],replace(maintien,touches=touche,ms=100),maintien]
                self._compter("taps_sur_maintien")
        if programme[-1].nom=="tenir" and programme[-1].ms is None:
            self.maintien_actif=programme[-1]
            # One additional SDK tick can pass before a freshly returned action applies.
            duree=max(650,round((self._latence()+.50)*1000))
            programme=[*programme[:-1],replace(programme[-1],ms=duree)]
            self._compter("holds_ouverts")
        action,_,self.point=compiler21(programme,w,h,self.point)
        if self.derniere_entree is not None and (scene:=self.derniere_entree["scene"]) is not None:
            effet = "hud_only" if not scene.playfield_cells and scene.hud_cells else (
                "no_effect" if not scene.playfield_cells else "local_move" if scene.playfield_cells<=16 else "motion")
            self._compter("effet_"+effet)
        self.dernier_ops,self.t_envoi=ops,t
        e={"cmd":ecrire21(ops),"scene":None,"epoque":self.epoque,
           "clic":ops[0].xy if len(ops)==1 and ops[0].nom=="clic" else None,
           "menu":self.etat!="playing","retour_menu":False}
        self.derniere_entree=e
        self.journal.append(e)
        if (xy:=next((x.xy2 or x.xy for x in reversed(ops) if x.xy),None)) is not None:
            self.cible,self.t_cible=xy,t
        if self.signature_test and self.signature_test==signature_essai25(ops) and action.tool!="skip":
            self.tests_tentes.append(self.signature_test)
            self.signature_test=()
            self.memoire.champs.pop("TEST",None)
            self._compter("tests_joues")
        action.meta.update(phase25=role,commande25=e["cmd"])
        return action

    def _observer_route(self,t,danger,score_change):
        if self.route.attente is None:
            return False
        quand,touche=self.route.attente
        if danger or score_change or self.etat!="playing" or self.scene.playfield_cells>200:
            self.route.abandonner()
            self._compter("routes_abandon_transition")
            return False
        if t-quand<.38:
            return True
        scene=self.derniere_entree["scene"] if self.derniere_entree else None
        self.route.attente=None
        if scene is None or not scene.connue:
            self.route.abandonner()
            self._compter("routes_abandon_sans_preuve")
            return False
        sens=self.axes.controles(t).get(touche)
        self.grille.observer(touche,scene,sens)
        if not scene.playfield_cells:
            self.route.abandonner()
            self._compter("routes_murs")
        return False

    def step(self,obs,tools):
        t=float(getattr(obs,"elapsed_s",0.) or 0.)
        image=Image.open(BytesIO(obs.image)).convert("RGB")
        if self.dernier_t is None or t<self.dernier_t:
            self._reset()
            self.index_partie+=1
            self._configurer(getattr(obs,"info",None) or {},image)
        self.dernier_t=t
        reste,held=self._percevoir(obs,image,t)
        self._traiter_coach(image,t)
        self.images.append((t,image))
        if t-self.derniere_vue_coach>=1.:
            self.vues_coach.append((t,image25(image,512)))
            self.derniere_vue_coach=t
        e=self.derniere_entree
        if (self.etat!="playing" and e and e["menu"] and not e["retour_menu"] and e["clic"]
                and e["scene"] is not None and t-self.t_envoi>=.38):
            if not (e["scene"].playfield_cells or e["scene"].hud_cells):
                self.menu_echecs[e["clic"]]+=1
            e["retour_menu"]=True

        danger=self._danger(t)
        rupture=self.scene.playfield_cells>200 and not self.scene.camera
        score_change=self.memoire.score!=self.dernier_score and self.dernier_score is not None
        self.dernier_score=self.memoire.score
        if rupture:
            self._invalider(nouvel_espace=True)
        elif danger and not self.dernier_danger:
            self._invalider()
        self.dernier_danger=danger
        if self._observer_route(t,danger or t<=max(self.autonome_jusque,self.camera_jusque,self.continu_jusque),
                                score_change):
            return Action("skip",{},{"phase25":"observation_route"})
        if (danger or score_change or self.etat!="playing") and self.route.file:
            self.route.abandonner()
        candidat_route=(self.mode_reflechi25 and self.etat=="playing" and self.t_mouvement_discret>=0
                        and t>max(self.autonome_jusque,self.camera_jusque,self.vertical_jusque,self.continu_jusque)
                        and not danger)
        calme=candidat_route and self.repos_n>=2 and reste<=.05 and t-self.t_envoi>=.38
        if not calme and self.route.file:
            self.route.abandonner()
        if calme and self.route.file:
            self._compter("routes_pas")
            return self._envoyer([self.route.prochain(t)],obs,image,t,"route")

        fini=self.job25.prendre()
        if fini is not None:
            contexte,resultat,ms=fini
            _,_,debut,role=contexte
            if role=="actor":
                self.latences.append(ms)
            if (contexte[:2]!=(self.index_partie,self.epoque) or danger and t-debut>.35
                    or role=="route" and not calme or t-debut>(10. if role=="route" else 1.6)):
                self._compter("reponses_perimees")
            elif resultat is None:
                self._compter("inference_erreurs")
            else:
                texte,coupe=resultat
                self._compter("reponse_vide",not texte)
                ops=commandes25(texte,self.avec_souris,route=role=="route",coupe=coupe)
                if role=="route":
                    ib=next((i for i,op in enumerate(ops) if (self.grille.pos,op.touches[0])
                             not in self.grille.murs),len(ops))
                    self._compter("routes_pas_deja_bloques",ib)
                    ops=ops[ib:]
                self._compter(role+"_valides",bool(ops))
                if not ops:
                    self._compter(role+"_invalides")
                    if role=="route":
                        self.prochain_route=t+1.2
                elif role=="route":
                    self.route.charger(ops)
                    self._compter("routes_chargees")
                    self._compter("routes_longueur",len(ops))
                    self._compter("routes_pas")
                    return self._envoyer([self.route.prochain(t)],obs,image,t,"route")
                else:
                    self.dernier_reseau=ops
        ouvert=self.maintien_actif is not None
        reste_utile=self._reste_utile(obs,reste,t)
        if self.dernier_reseau and (reste_utile<=.22 or ouvert or rupture or danger):
            if reste-reste_utile>.2:
                self._compter("attentes_finales_replanifiees")
            ops,self.dernier_reseau=self.dernier_reseau,None
            return self._envoyer(ops,obs,image,t,"actor")

        info=getattr(obs,"info",None) or {}
        tick=(info.get("grid_frames") or 4)/(info.get("fps") or 20)
        # Compare the time remaining at the next SDK decision with the prefetch horizon.
        avant_fin=reste_utile<=0 or self.pipeline_continu25 and reste_utile-tick<=max(.35,self._latence()+.12)
        if not self.dernier_reseau and self.job25.future is None and (avant_fin or danger or rupture):
            # Allow quiet games to admit a second observation before starting the next fast call.
            attendre_repos=(candidat_route and not calme and suite_taps25(self.dernier_ops)
                            and t>=self.prochain_route and t-self.t_envoi<.65+duree25(self.dernier_ops)/1000.)
            if not attendre_repos:
                if reste>0:
                    self._compter("pipelined")
                self._lancer(self.job25,image,t,"route" if calme and t>=self.prochain_route else "actor",danger=danger)
        if (ouvert and 0 < reste <= .21 and self.job25.future is not None
                and self.etat=="playing" and not danger and not rupture):
            op=self.maintien_actif
            if set(op.touches)==set(held.get("keys") or ()) and set(op.boutons)==set(held.get("buttons") or ()):
                info=getattr(obs,"info",None) or {}
                w,h=info.get("width") or image.width,info.get("height") or image.height
                maintien,_,_=compiler21([replace(op,ms=400)],w,h,self.point)
                maintien.meta["phase25"]="prolonger_hold"
                self._compter("holds_relais")
                return maintien
        return Action("skip",{},{"phase25":"pipeline" if reste or held.get("keys") or held.get("buttons") else "attente"})

    def bilan25(self):
        return {"statistiques":dict(self.causes_episode)}
