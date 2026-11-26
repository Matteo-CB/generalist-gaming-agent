"""Acteur visuel à horizon adaptatif et coach épisodique."""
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

from PIL import ImageChops

from agent.commandes_phase7 import PAT_TOUCHE, canonique_commande
from agent.phase10 import TOUCHES10, capacites_vlm10, compact_brief10, macro_active10
from agent.phase11 import AgentPhase11, ClientQwen11, _curseur11, vision_acteur11, vision_coach11
from agent.protocole import Action, grille_vers_pixels


ACTEUR12 = (
    'Play NOW toward the public goal. Output compact JSON only: {"see":"visible state and positions",'
    '"plan":["intent"]}. In see use a short phrase, typically 5 to 8 words, at most 14: '
    'avatar region, target or hazard region, and state. Use relative regions unless coordinates matter. '
    'Use exact keys joined by +. Combine keys and one pointer intent using + if the brief calls for '
    'simultaneous input. A click is one pulse and positions the cursor. List separate cursor actions '
    'as separate JSON strings. Give follow-through with a useful held key, or a different target, '
    'when needed. Do not keep clicking a target with a visible error or no effect. If controls allow '
    'scrolling the view, expose a different area when current targets are blocked, then inspect it. '
    'Use the visually indicated button in a menu. In active play aim or move toward the next reachable '
    'objective and avoid observed hazards. Wait only for a visible reason. Change course on a loop.'
)
COACH12 = (
    'Use the four chronological public game images and the previous playbook. Keep confirmed mechanics '
    'and add or correct them only when observations support it. Give a concrete tactic from the latest image '
    'and a failure to avoid. Output four short lines STATE: MENU|PLAYING|GAME_OVER, MECHANICS:, STRATEGY:, AVOID:.'
)
POINTEUR12 = re.compile(r"([mchrd])\s*([0-9]{1,3})(?:\s*,\s*|\s+)([0-9]{1,3})", re.I)
SEPARATEUR_INTENTIONS12 = re.compile(r"\s*->\s*|(?<=[0-9])\s+(?=[mchrd]\s*[0-9])", re.I)
TOUCHE_IMPERATIVE12 = re.compile(r"press\s+['\"‘’]?(\w+)['\"‘’]?(?:\s+to\s+(?:start|restart|continue|resume)(?:\s+(?:the\s+)?game)?)?", re.I)
TOUCHE_BRIEF12 = re.compile(rf"\b(?:press|tap)\s+['\"‘’]?({PAT_TOUCHE})['\"‘’]?(?=\W|$)", re.I)
DUREE12 = re.compile(r"(.+?)\s*>\s*(50|100|150|200)\s*ms", re.I)
DEMARRER_TOUCHE12 = re.compile(r"\b(?:press\s+)?any key to (?:start|begin|continue|resume)(?: the game)?\b", re.I)
CLIC_DROIT12 = re.compile(r"\bright[- ]click\b|\bright mouse button\b|\bclic droit\b", re.I)
MAINTIEN12 = re.compile(
    r"\b(?:hold|maintain)\b[^.;\n]{0,48}\b(?:left mouse button|left button|mouse button|left click)\b"
    r"|\b(?:maintenir|maintenez)\b[^.;\n]{0,48}\bbouton gauche\b", re.I)
ERREURS12 = (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError)
ZONE_MOBILE12 = .005
ECHEC_VISIBLE12 = re.compile(r"\b(?:cannot|can't|can’t|blocked|inaccessible|indestructible|invalid target|not reachable)\b", re.I)


def lire_plan12(texte):
    if not isinstance(texte, str):
        return "", None
    texte = texte[:1200]
    debut = texte.find("{")
    if debut < 0:
        return "", None
    try:
        objet, _ = json.JSONDecoder().raw_decode(texte, debut)
    except (ValueError, RecursionError):
        return "", None
    if type(objet) is not dict or set(objet) not in ({"plan"}, {"see", "plan"}):
        return "", None
    see, plan = objet.get("see", ""), objet["plan"]
    if not isinstance(see, str) or not isinstance(plan, list) or not 1 <= len(plan) <= 4:
        return "", None
    if any(type(x) is not str or not x.strip() or len(x) > 100 for x in plan):
        return "", None
    return " ".join(compact_brief10(see, 160).split()[:14]), plan


def pointeurs12(cap, controles):
    ops = {code: nom for code, outil, nom in (
        ("m", "move", "move"), ("c", "click", "left click"), ("d", "drag", "drag while holding left")
    ) if outil in cap.souris}
    if "c" in ops and CLIC_DROIT12.search(controles):
        ops["r"] = "right click"
    if "c" in ops and MAINTIEN12.search(controles):
        ops["h"] = "hold left at target"
    return ops


def capacites_acteur12(controles, description, outils):
    cap = capacites_vlm10(controles, description, outils)
    touches = dict.fromkeys(cap.cles.values())
    enum = {
        cle for outil in outils or () if outil.name in {"press_key", "key_down", "key_up"}
        for cle in (outil.parameters.get("properties", {}).get("key", {}).get("enum") or ())
    }
    for m in TOUCHE_BRIEF12.finditer(controles):
        cle = canonique_commande(m[1])
        if cle and cap.profil.permet(cle) and (not enum or cle in enum):
            touches[cle] = None
    return replace(cap, cles=dict(zip(TOUCHES10, touches)))


def systeme_acteur12(description, controles, cap, ops):
    noms = ", ".join(cap.cles.values()) or "none"
    souris = ", ".join(f"{code}X,Y {nom}" for code, nom in ops.items()) or "none"
    return (f"{ACTEUR12}\nGoal: {compact_brief10(description, 600)}"
            f"\nControls: {compact_brief10(controles, 660)}"
            f"\nLegal keys: {noms}. Pointer ops on grid 0..999: {souris}.")


def compiler_plan12(plan, cap, ops, largeur, hauteur, horizon, *, demarrage_libre=False):
    """Compile 1 à 4 intentions sans répéter un clic pour remplir le temps."""
    if not plan or "sequence" not in cap.outils:
        return None, ()
    touches = {t.casefold(): t for t in cap.cles.values()}
    segments = [s for texte in plan for s in SEPARATEUR_INTENTIONS12.split(texte)]
    if len(segments) > 8:
        return None, ()
    intentions = []
    for texte in segments:
        s = texte.strip()
        poids = 200
        if duree := DUREE12.fullmatch(s):
            s, poids = duree[1].strip(), int(duree[2])
        if demarrage_libre and DEMARRER_TOUCHE12.fullmatch(s):
            s = next(iter(touches), "")
        if imperative := TOUCHE_IMPERATIVE12.fullmatch(s):
            s = imperative[1]
        cles, pointeur = [], None
        if s.casefold() != "wait":
            for partie in s.split("+"):
                terme = partie.strip().casefold()
                if terme in touches:
                    if touches[terme] not in cles:
                        cles.append(touches[terme])
                elif (m := POINTEUR12.fullmatch(terme)) and m[1] in ops:
                    cible = m[1], int(m[2]), int(m[3])
                    if pointeur is None:
                        pointeur = cible
                    elif pointeur[1:] != cible[1:] or "m" not in (pointeur[0], cible[0]):
                        return None, ()
                    elif pointeur[0] == "m":
                        pointeur = cible
                else:
                    return None, ()
        intentions.append((cles, pointeur, poids))

    # Un déplacement suivi du même clic est déjà inclus dans le clic positionné.
    compacts = []
    for cles, p, poids in intentions:
        if (p and p[0] in ("c", "r", "h") and compacts and compacts[-1][0] == cles
                and compacts[-1][1] == ("m", *p[1:])):
            compacts.pop()
        compacts.append((cles, p, poids))

    # Les indications de durée distribuent le temps entre les intentions.
    total = sum(poids for _,_,poids in compacts)
    courant = precedent = 0
    etapes = []
    clics = set()
    signature = []
    for cles, p, poids in compacts:
        courant += poids
        prochain = (courant*horizon + total-1)//total
        ms = prochain-precedent
        precedent = prochain
        op, x, y = p if p else ("", 0, 0)
        position = {"x": x, "y": y} if p else {}
        pas = {"keys": cles, "buttons": [], **position}
        # Les clics identiques adjacents ou répétés dans le même plan restent un seul appui.
        if op in ("c", "r") and p not in clics:
            clics.add(p)
            impulsion = min(80, ms)
            etapes.append({**pas, "buttons": ["right" if op == "r" else "left"], "duration_ms": impulsion})
            if ms > impulsion:
                etapes.append({**pas, "duration_ms": ms-impulsion})
        else:
            etapes.append({**pas, "buttons": ["left"] if op in ("h", "d") else [], "duration_ms": ms})
        cle = (tuple(sorted(cles)), op, x//80, y//80)
        if not signature or signature[-1] != cle:
            signature.append(cle)
    etapes.append({"keys": [], "buttons": [], "duration_ms": 0})
    params = grille_vers_pixels({"steps": etapes}, largeur, hauteur)
    action = cap.verifier(Action("sequence", params, {"phase": "vlm12"}), largeur, hauteur)
    return action, tuple(signature)


def fraction_mouvement12(a, b):
    if a is None or b is None:
        return 0.
    histogramme = ImageChops.difference(a, b).histogram()
    return sum(histogramme[19:])/(a.width*a.height)


def touches_vue12(controles, touches):
    """Identifie uniquement une commande de déplacement de la vue déclarée dans le brief."""
    if not any(re.search(r"\barrow\s+keys?\b", clause, re.I)
               and re.search(r"\b(?:scroll|pan)\b", clause, re.I)
               for clause in re.split(r"[.!?;\n]", controles)):
        return ()
    return tuple(k for k in touches if k in {"ArrowLeft","ArrowRight","ArrowUp","ArrowDown"})


def couvrir_vue12(action, cap, largeur, hauteur, direction, horizon, *, conserver_clic):
    clic = next((e for e in action.params["steps"] if e.get("buttons") and "x" in e), None)
    if (conserver_clic and clic is None) or direction not in cap.cles.values():
        return None
    pas = []
    reste = horizon
    if conserver_clic:
        impulsion = min(80, clic["duration_ms"])
        pas.append({**clic, "duration_ms":impulsion})
        reste -= impulsion
    pas.append({"keys":[direction], "buttons":[], "duration_ms":reste})
    pas.append({"keys":[], "buttons":[], "duration_ms":0})
    return cap.verifier(Action("sequence", {"steps":pas}, {"phase":"reprise_vue12"}), largeur, hauteur)


def prolongation_courte12(action, signature, cap, largeur, hauteur):
    """Prolonge une seule grille la dernière intention continue déjà validée."""
    if not signature:
        return None
    dernier = action.params["steps"][-2]
    touches = set(cap.profil.directions)
    cles = [k for k in dernier["keys"] if k in touches]
    bouton = signature[-1][1] == "h" and dernier.get("buttons") == ["left"]
    if not cles and not bouton:
        return None
    position = {k: dernier[k] for k in ("x","y") if k in dernier} if bouton else {}
    pas = {"keys":cles, "buttons":["left"] if bouton else [], "duration_ms":200, **position}
    fin = {"keys":[], "buttons":[], "duration_ms":0}
    return cap.verifier(Action("sequence", {"steps":[pas,fin]}, {"phase":"transition12"}), largeur, hauteur)


def oscillation12(plans, scenes):
    if len(plans) < 4 or len(scenes) < 2:
        return False
    t, image = scenes[-1]
    avant, ancienne = min(scenes, key=lambda x: abs(t-3-x[0]))
    if not 2.5 <= t-avant <= 3.6 or fraction_mouvement12(image, ancienne) > .025:
        return False
    a, b, c, d = tuple(plans)[-4:]
    return bool(a and b and a == c and b == d)


def fusion_playbook12(ancien, texte):
    maj = {}
    for ligne in texte.splitlines()[:8]:
        nom, delim, valeur = ligne.partition(":")
        nom = nom.strip().upper()
        valeur = compact_brief10(valeur, 96)
        if delim and nom in {"STATE", "MECHANICS", "STRATEGY", "AVOID"} and valeur:
            maj[nom] = valeur
    if maj.get("STATE") not in {"MENU", "PLAYING", "GAME_OVER"}:
        return None
    fusion = {**ancien, **maj}
    for nom in ("MECHANICS", "AVOID"):
        if nom not in maj:
            continue
        nouveau = maj[nom]
        if nouveau.casefold() in {"none", "unknown", "unchanged", "same", "?"}:
            fusion[nom] = ancien.get(nom, "")
            continue
        if nouveau.casefold().startswith("corrected:"):
            fusion[nom] = nouveau.partition(":")[2].strip()
            continue
        memoire = [x for x in ancien.get(nom, "").split(" / ") if x]
        if nouveau.casefold() not in {x.casefold() for x in memoire}:
            memoire.append(nouveau)
        fusion[nom] = " / ".join(memoire[-2:])
    return fusion


class ClientQwen12(ClientQwen11):
    def __call__(self, image, dynamic, *, systeme, coach=False):
        mem = io.BytesIO()
        image.save(mem, format="JPEG", quality=80)
        data = {
            "model": "phase11-qwen", "temperature": 0, "max_tokens": 84 if coach else 96,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": systeme},
                         {"role": "user", "content": [{"type": "text", "text": dynamic},
                          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                            + base64.b64encode(mem.getvalue()).decode("ascii")}}]}],
        }
        req = Request(self.url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=5 if not coach else 8) as rep:
            reponse = json.load(rep)
        usage = reponse.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        choix = reponse["choices"][0]
        return (choix["message"].get("content") or "", int(details.get("cached_tokens", 0) or 0),
                int(usage.get("prompt_tokens", 0) or 0), choix.get("finish_reason"))


class AgentPhase12(AgentPhase11):
    def __init__(self, backend=None):
        mode = os.environ.get("GGA_PHASE12_BACKEND") or os.environ.get("GGA_PHASE11_BACKEND")
        if backend is None and mode == "sglang":
            backend = ClientQwen12()
        if backend is None and mode == "relais":
            def backend(image, texte, *, systeme, coach=False):
                if coach:
                    return "STATE: PLAYING\nMECHANICS: observe motion\nSTRATEGY: explore", 0, 0, "stop"
                m = re.search(r"Legal keys: (\w+)", systeme)
                plan = [m[1] if m and m[1] != "none" else "wait"]
                return json.dumps({"see": "Avatar on left, open path right", "plan": plan}), 0, 0, "stop"
        super().__init__(backend)
        self.cache_acteur = deque(maxlen=3000)
        self.mouvements = deque(maxlen=3000)
        self.horizons_ms = deque(maxlen=3000)
        self.ages_application_sdk_ms = deque(maxlen=3000)
        self.see_exemples = deque(maxlen=12)
        self.etat12()

    def etat12(self):
        self.systeme12 = None
        self.ops12 = {}
        self.scenes12 = deque(maxlen=25)
        self.plans12 = deque(maxlen=4)
        self.actions_vlm12 = deque(maxlen=4)
        self.recent12 = deque(maxlen=12)
        self.coach_temps = deque(maxlen=4)
        self.regles12 = {}
        self.mouvement12 = 0.
        self.loop12 = False
        self.alerte_coach12 = False
        self.prochain_coach = 6.
        self.origine_appliquee12 = None
        self.dernier_pointeur12 = None
        self.prochaine_image_coach12 = 0.
        self.touches_vue12 = ()
        self.demarrage_libre12 = False
        self.points_recents12 = deque(maxlen=6)
        self.reprises_vue12 = 0
        self.explorer_jusqua12 = -1.
        self.prolonger_vue12 = None
        self.transition12 = None

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        self.etat12()

    def _quantifier12(self, image, obs, t):
        avant = self.precedent_visuel
        self._quantifier(image, obs, t)
        vue = self.precedent_visuel
        if vue is None:
            return
        delta = fraction_mouvement12(avant, vue)
        self.mouvements.append(delta)
        self.mouvement12 = .55*self.mouvement12 + .45*delta
        self.scenes12.append((t, vue))
        if image and t+.001 >= self.prochaine_image_coach12:
            self.frames_coach.append(image)
            self.coach_temps.append(t)
            self.prochaine_image_coach12 = 1.5*(int((t+.001)/1.5)+1)
        held = obs.held or {}
        pointeur = _curseur11(held.get("pointer"))
        action = list(held.get("keys") or ()) + list(held.get("buttons") or ())
        if pointeur is not None and self.dernier_pointeur12 not in (None, pointeur):
            action.append("pointer")
        self.dernier_pointeur12 = pointeur
        self.recent12.append(f"{'+'.join(action)[:36] or 'idle'}>{100*delta:.1f}%")
        boucle = oscillation12(self.plans12, self.scenes12)
        if boucle and not self.loop12:
            self.statistiques["boucles_detectees"] += 1
        self.loop12 = boucle

    def _inferer12(self, jauge, texte, systeme, *, coach=False):
        origine = perf_counter()
        image = vision_coach11(list(jauge)) if coach else vision_acteur11(*jauge)
        if not coach:
            limite = 352 if "Cadence: fast" in texte else 448
            image.thumbnail((limite, 380))
        rep, cache, tokens, fin = self.vlm(image, texte, systeme=systeme, coach=coach)
        return rep, cache, tokens, fin, 1000*(perf_counter()-origine)

    def _coach_du12(self, t):
        alerte = self.immo >= 5 or self.loop12
        return (len(self.frames_coach) == 4 and (t >= self.prochain_coach
                or (alerte and not self.alerte_coach12 and t-self.dernier_coach >= 8.)))

    def _recevoir_coach12(self, maintenant):
        if self.coach_venir is None or not self.coach_venir[-1].done():
            return
        partie, origine, futur = self.coach_venir
        self.coach_venir = None
        try:
            texte, cache, _, _, ms = futur.result()
            self.latences_coach_ms.append(ms)
            self.statistiques["coach_reponses"] += 1
            self.statistiques["coach_tokens_cache"] += cache
            if partie == self.index_partie and maintenant-origine <= 8:
                nouveau = fusion_playbook12(self.regles12, texte)
                if nouveau:
                    self.regles12 = nouveau
                    self.etat_semantique = nouveau["STATE"]
                    self.playbook = " | ".join(f"{k}: {v}" for k, v in nouveau.items() if v)
                    self.statistiques["coach_appliques"] += 1
                    return
            self.statistiques["coach_ecartes"] += 1
        except ERREURS12:
            self.statistiques["coach_erreurs"] += 1

    def _lancer_coach12(self, t, maintenant, description, controles, horizon):
        if self.coach_pool is None or self.coach_venir is not None or self.a_venir is not None:
            return
        if horizon < 800 or not self._coach_du12(t):
            return
        contexte = (f"Goal: {compact_brief10(description, 460)}\nControls: {compact_brief10(controles, 460)}"
                    f"\nPrevious: {self.playbook or 'none'}"
                    f"\nRecent inputs and visual changes: {' | '.join(self.recent12)}"
                    f"\nImage times: {', '.join(f'{v:.1f}s' for v in self.coach_temps)}")
        self.coach_venir = (self.index_partie, maintenant, self.coach_pool.submit(
            self._inferer12, tuple(self.frames_coach), contexte, COACH12, coach=True))
        self.alerte_coach12 = self.immo >= 5 or self.loop12
        self.dernier_coach, self.prochain_coach = t, t+14.
        self.statistiques["coach_demandes"] += 1

    def _dynamic12(self, horizon):
        effets = []
        for cle, pts in self.effets.items():
            if len(pts) >= 2:
                x, y, v = (median(c) for c in zip(*pts))
                effets.append(f"{cle} at {int(x)},{int(y)} {v:.1f}%")
        alerte = "\nSTUCK: find a visible start or a different useful input." if self.immo >= 5 else ""
        if self.loop12:
            alerte += "\nLOOP_DETECTED: choose a new region or direction; stop retrying the failed target."
        rapide = self.mouvement12 >= .020
        rythme = ("Cadence: fast. See: avatar and nearest hazard in 4 to 6 words. "
                 "Prefer one sustained compact combined intent if possible."
                 if rapide else "Cadence: regular. Use 1 to 3 distinct intents and 4 to 7 words in see.")
        return (f"Plan for {horizon} ms. {rythme} Use compact JSON."
                f"\nVERIFIED_CONTROLS: {', '.join(effets[:5]) or 'unknown'}"
                f"\nTried: {' | '.join(self.actions_vlm12) or 'none'}"
                f"\nRecent: {' | '.join(list(self.recent12)[-4:]) or 'start'}"
                f"\nPlaybook: {self.playbook or 'inspect the scene'}{alerte}")

    def _reprise_vue12(self, action, see, t, largeur, hauteur, horizon):
        if not self.touches_vue12 or self.etat_semantique in {"MENU","GAME_OVER"}:
            return action
        pas = action.params["steps"]
        if any(e["keys"] for e in pas):
            return action
        cible = next((e for e in pas if "x" in e), None)
        if cible is None:
            return action
        point = (cible["x"]//max(1, largeur//16), cible["y"]//max(1, hauteur//16))
        repetitions = sum(p == point for p in self.points_recents12)
        self.points_recents12.append(point)
        echec = ECHEC_VISIBLE12.search(see) is not None
        if echec or (repetitions >= 2 and (self.loop12 or self.mouvement12 < .008)):
            self.explorer_jusqua12 = t+8.
        if t >= self.explorer_jusqua12:
            return action
        # Un balayage de deux décisions par direction évite l’alternance immédiate.
        direction = self.touches_vue12[(self.reprises_vue12//2)%len(self.touches_vue12)]
        conserver = not echec and not repetitions and any(e.get("buttons") for e in pas)
        reprise = couvrir_vue12(action, self.cap, largeur, hauteur, direction, horizon, conserver_clic=conserver)
        if reprise is not None:
            self.reprises_vue12 += 1
            self.statistiques["reprises_vue"] += 1
            return reprise
        return action

    def _recevoir_acteur12(self, t, maintenant, largeur, hauteur):
        if self.a_venir is None or not self.a_venir[-1].done():
            return
        partie, origine_t, origine, horizon, futur = self.a_venir
        self.a_venir = None
        try:
            texte, cache, tokens, fin, ms = futur.result()
            if partie != self.index_partie:
                return
            self.latences_inference_ms.append(ms)
            self.statistiques["reponses"] += 1
            self.statistiques["acteur_tokens_cache"] += cache
            self.statistiques["acteur_tokens_prompt"] += tokens
            self.statistiques["acteur_tronques"] += fin == "length"
            self.cache_acteur.append(cache)
            see, plan = lire_plan12(texte)
            if see:
                self.statistiques["see_reponses"] += 1
                self.see_exemples.append({"t_s": round(origine_t, 3), "see": see, "plan": plan})
            action, signature = compiler_plan12(plan, self.cap, self.ops12, largeur, hauteur, horizon,
                                                demarrage_libre=self.demarrage_libre12)
            if action is None:
                self.reponses_invalides.append(texte[:240])
                return
            self.statistiques["macros_strictes"] += 1
            self.statistiques["macros_compilees"] += 1
            self.reponses_valides.append(texte[:240])
            if max(t-origine_t, maintenant-origine) > self.age_max:
                self.statistiques["conseils_perimes"] += 1
            elif macro_active10(action):
                description_action = " -> ".join(plan)[:64]
                action = self._reprise_vue12(action, see, t, largeur, hauteur, horizon)
                if action.meta.get("phase") == "reprise_vue12":
                    touches = action.params["steps"][-2]["keys"]
                    description_action = json.dumps(touches, separators=(",",":"))
                self.macro_prete = (action, origine_t, origine, horizon, signature, description_action)
        except ERREURS12 as e:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm.append(f"{type(e).__name__} {e}"[:240])

    def _step10(self, obs, tools, maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour += 1
        self.dernier_temps = t = float(obs.elapsed_s)
        largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
        description, controles = str(obs.info.get("description", "")), str(obs.info.get("controls", ""))
        if self.cap is None:
            self.cap = capacites_acteur12(controles, description, tools)
            self.ops12 = pointeurs12(self.cap, controles)
            self.touches_vue12 = touches_vue12(controles, self.cap.cles.values())
            self.demarrage_libre12 = DEMARRER_TOUCHE12.search(controles) is not None
            self.systeme12 = systeme_acteur12(description, controles, self.cap, self.ops12)
        held = obs.held or {}
        reste = max(0., float(obs.program_left_s))
        self.statistiques["decisions"] += 1
        self.statistiques["captures_entrees_maintenues"] += bool(held.get("keys") or held.get("buttons"))
        if self.origine_appliquee12 is not None:
            ok = obs.last_action.get("ok")
            self.statistiques["macros_accusees"] += ok is True
            self.statistiques["refus"] += ok is False
            if ok is True:
                self.ages_application_sdk_ms.append(1000*(t-self.origine_appliquee12))
            self.origine_appliquee12 = None
        image = obs.image
        precedent = min(self.frames11, key=lambda x: abs(t-.20-x[0]))[1] if self.frames11 else None
        if image:
            self.frames11.append((t, image))
        self._quantifier12(image, obs, t)
        if self.immo < 5 and not self.loop12:
            self.alerte_coach12 = False
        self._recevoir_coach12(maintenant)
        self._recevoir_acteur12(t, maintenant, largeur, hauteur)
        if self.macro_prete:
            action, origine_t, origine, horizon, signature, description_action = self.macro_prete
            age = max(t-origine_t, maintenant-origine)
            if age > self.age_max:
                self.statistiques["macros_expirees_en_file"] += 1
                self.macro_prete = None
            elif reste <= (.42 if self.mouvement12 >= .020 else .28 if horizon <= 600 else .22):
                self.ages_application_ms.append(1000*age)
                self.horizons_ms.append(horizon)
                self.plans12.append(signature)
                self.actions_vlm12.append(description_action)
                self.origine_appliquee12 = origine_t
                self.macro_prete = None
                self.statistiques["macros_emises"] += 1
                reprise = action.meta.get("phase") == "reprise_vue12"
                self.statistiques["reprises_vue_appliquees"] += reprise
                self.prolonger_vue12 = (action.params["steps"][-2]["keys"][0], t+horizon/1000+.4) if reprise else None
                self.transition12 = None
                if (horizon <= 600 or self.mouvement12 >= .020) and not reprise:
                    transition = prolongation_courte12(action, signature, self.cap, largeur, hauteur)
                    if transition:
                        self.transition12 = (transition, t+horizon/1000+.2)
                self._lancer_coach12(t, maintenant, description, controles, horizon)
                return self._commander10(action)
        latence = median(list(self.latences_inference_ms)[-16:])/1000 if self.latences_inference_ms else .35
        if (self.executant is not None and self.coach_venir is None and self.a_venir is None
                and self.macro_prete is None and image and reste <= latence+.21):
            rapide = (latence < .42 and self.mouvement12 >= ZONE_MOBILE12
                      and not (self.immo >= 3 and self.etat_semantique in {"MENU", "GAME_OVER"})
                      and t >= self.explorer_jusqua12
                      and not self._coach_du12(t))
            horizon = 600 if rapide else 1000
            forme = (image, precedent, self.cap.souris, _curseur11(held.get("pointer")), largeur, hauteur)
            futur = self.executant.submit(self._inferer12, forme, self._dynamic12(horizon), self.systeme12)
            self.a_venir = (self.index_partie, t, maintenant, horizon, futur)
            self.statistiques["demandes"] += 1
            self.statistiques["demandes_horizon_court"] += rapide
        if (self.transition12 and self.a_venir is not None and reste <= .22
                and not self.loop12 and self.etat_semantique not in {"MENU","GAME_OVER"}):
            transition, echeance = self.transition12
            self.transition12 = None
            if t <= echeance and self.mouvement12 < .15:
                self.statistiques["transitions_horizon_court"] += 1
                return self._commander10(transition)
        if reste <= .05:
            if action := self._degager11(t, largeur, hauteur, self.cap, controles, description):
                return self._commander10(action)
            # Une seule grille de prolongation pour une vue déjà en déplacement.
            if self.prolonger_vue12 and self.a_venir and t < self.explorer_jusqua12:
                touche, echeance = self.prolonger_vue12
                self.prolonger_vue12 = None
                if t <= echeance and self.etat_semantique not in {"MENU", "GAME_OVER"}:
                    action, _ = compiler_plan12([touche], self.cap, self.ops12, largeur, hauteur, 200)
                    if action:
                        self.statistiques["reprises_vue_prolongees"] += 1
                        return self._commander10(Action(action.tool,action.params,{"phase":"prolongation_vue12"}))
        return self._commander10(Action("skip", {}, {"phase": "continuite12" if reste else "attente12"}))
