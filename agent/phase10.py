"""Acteur VLM direct et transport borné des macros GGA 1.3."""
from __future__ import annotations

import io
import json
import os
import re
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from PIL import Image, ImageDraw, ImageStat, ImageChops

from agent.agent import Agent
from agent.commandes_phase7 import PAT_TOUCHE, canonique_commande, capacites_publiques
from agent.protocole import Action, OUTILS_VALIDES, grille_vers_pixels, verifier_cles_chaine
from agent.vlm_phase10 import charger_backend10

try:
    from gga.protocol import validate as valider_gga10
except ImportError:
    valider_gga10 = None


PREFILL10 = '{"plan":['
TOUCHES10 = "ABCDEFGHIJKLMNOPQRSTUV"
PAS_CLAVIER10 = re.compile(r"([A-V]{1,2}|-)([1-4])?\Z")
PAS_SOURIS10 = re.compile(r"([mcldr])(\d{1,3}),(\d{1,3})(?:/([1-4]))?\Z")
PAS_NOMME10 = re.compile(r"([a-zA-Z0-9]+(?:\+[a-zA-Z0-9]+)?)(?:@([1-4]))?\Z")
ACTION_DECL10 = re.compile(rf"(?im)^(?:\s*[-*]\s*)?({PAT_TOUCHE})\s*[:=]")
DEMARRAGE10 = re.compile(r"\b(?:start|restart|retry|play again|resume|démarrer|recommencer|relancer|reprendre)\b", re.I)
SOURIS10 = re.compile(r"\b(?:mouse|click|pointer|drag|cursor|clic|cliquer|souris)\b", re.I)
STUCK_MIN10 = .004


@dataclass(frozen=True)
class Capacites10:
    profil: object
    cles: dict
    outils: frozenset
    souris: frozenset
    redemarrage: tuple
    clic_demarrage: bool

    def verifier(self, acte, largeur, hauteur):
        if acte.tool not in self.outils or not self.profil.verifier(acte, self.outils):
            return None
        try:
            verifier_cles_chaine(acte.params)
            verifier_cles_chaine(acte.meta)
            if valider_gga10 is not None:
                valider_gga10(acte.tool, acte.params, largeur, hauteur)
        except (TypeError, ValueError, OverflowError):
            return None
        return acte


def capacites_vlm10(controles, description, outils):
    profil = capacites_publiques(controles)
    noms = frozenset(t.name for t in outils) if outils else frozenset(OUTILS_VALIDES)
    demandes = set()
    demarrage = []
    for fragment in re.split(r"[.;\n]", controles + "\n" + description):
        if not DEMARRAGE10.search(fragment):
            continue
        if re.search(r"\benter\b|\breturn\b", fragment, re.I):
            demarrage.append("Enter")
        if re.search(r"\bspace(?:bar)?\b|\bespace\b", fragment, re.I):
            demarrage.append("Space")
    touches = list(profil.touches)
    if not profil.fermees:
        touches.extend(canonique_commande(m[1]) for m in ACTION_DECL10.finditer(controles))
        touches.extend(demarrage)
        if not any(touches) and re.search(r"\bkeyboard\b|\bkeys?\b|\bclavier\b|\btouches?\b", controles, re.I):
            touches.extend(("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter"))
    effectives = tuple(t for t in dict.fromkeys(touches) if t and profil.permet(t))
    if outils:
        for t in outils:
            if t.name in {"press_key", "key_down", "key_up"}:
                enum = t.parameters.get("properties", {}).get("key", {}).get("enum")
                if enum is not None:
                    demandes.update(enum)
    if demandes:
        effectives = tuple(t for t in effectives if t in demandes)
    souris = frozenset(noms & {"click", "move", "drag"} if profil.souris or SOURIS10.search(controles) else ())
    clic_demarrage = any(DEMARRAGE10.search(f) and re.search(r"\bclick|\bclic", f, re.I)
                         for f in re.split(r"[.;\n]", controles))
    return Capacites10(profil, dict(zip(TOUCHES10, effectives)), noms, souris,
                       tuple(t for t in dict.fromkeys(demarrage) if t in effectives), clic_demarrage)


def vision_vlm10(courante, precedente, souris):
    with Image.open(io.BytesIO(courante)) as source:
        vue = source.convert("RGB").resize((352, 224), Image.Resampling.BILINEAR)
    canevas = Image.new("RGB", (512, 244), "#10131c")
    canevas.paste(vue, (0, 20))
    d = ImageDraw.Draw(canevas)
    d.text((4, 4), "NOW", fill="white")
    if precedente:
        try:
            with Image.open(io.BytesIO(precedente)) as source:
                derniere = source.convert("RGB").resize((160, 104), Image.Resampling.BILINEAR)
            canevas.paste(derniere, (352, 20))
            d.text((358, 4), "EARLIER", fill="white")
        except (OSError, ValueError):
            pass
    if souris:
        traits = Image.new("RGBA", canevas.size)
        guide = ImageDraw.Draw(traits)
        for i in range(5):
            x, y = round(i * 351 / 4), 20 + round(i * 223 / 4)
            guide.line((x, 20, x, 243), fill=(240, 245, 255, 63))
            guide.line((0, y, 351, y), fill=(240, 245, 255, 63))
            signe = str(min(999, i * 250))
            d.text((min(x, 333), 20), signe, fill="white", stroke_width=1, stroke_fill="black")
            d.text((0, min(y, 229)), signe, fill="white", stroke_width=1, stroke_fill="black")
        canevas.paste(traits, mask=traits.getchannel("A"))
    return canevas


def compact_brief10(texte, limite):
    texte = re.sub(r"<[^>]{1,100}>", " ", str(texte))
    texte = re.sub(r"[\x00-\x1f]+", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()[:limite]


def prompt_vlm10(description, controles, cap, historique, bloque, restantes):
    touches = tuple(cap.cles.values())
    carte = ", ".join(touches) or "none"
    premier, second = (touches+("wait", "wait"))[:2]
    exemples = ",".join(json.dumps(c) for c in (premier, premier, second, premier))
    pointeur = ""
    if cap.souris:
        commandes = []
        if "move" in cap.souris: commandes.append('m500,500 hover')
        if "click" in cap.souris: commandes.append('c500,500 click left, r500,500 click right if declared')
        if "drag" in cap.souris: commandes.append('d500,500 hold/move left')
        pointeur = f' Pointer grid 0..999 is on NOW. Mouse ops: {", ".join(commandes)}.'
        if not cap.cles and "click" in cap.souris:
            exemples = '"c500,500","wait","wait","wait"'
    contexte = " | ".join(historique) or "first observation"
    alerte = " STUCK: choose a different legal action or the visible start/retry control." if bloque else ""
    return (
        "Control the game on NOW, EARLIER is a past frame. Follow the public brief. "
        "Output only JSON, using exact key names or wait. Prefer 4 strings, 200ms each. Total 800-1200ms. "
        "Optional duration @1=50ms, @2=100ms, @3=150ms, @4=200ms; use / instead of @ for pointer. "
        "Repeat a key to hold it. Join two keys with + to hold them together. "
        f'Format: {{"plan":[{exemples}]}}. Allowed keys: {carte}.{pointeur} '
        f"Transport tools (never return these tool names): {', '.join(sorted(cap.outils))}. "
        f"Goal: {compact_brief10(description, 960)}. Controls: {compact_brief10(controles, 650)}. "
        f"Last actions: {contexte}. Time currently committed: {restantes:.1f}s.{alerte}"
    )


def lire_macro10(texte):
    if type(texte) is not str:
        return None
    texte = texte.strip()[:1600]
    if texte.startswith("["):
        texte = '{"plan":' + texte
        if not texte.endswith("}"):
            texte += "}"
    try:
        obj = json.loads(texte)
    except (ValueError, RecursionError):
        return None
    if type(obj) is not dict or set(obj) != {"plan"}:
        return None
    p = obj["plan"]
    return p if type(p) is list and 1 <= len(p) <= 8 and all(type(e) is str and len(e) < 24 for e in p) else None


def clavier_macro10(entree, cap):
    atome = entree.removeprefix("/")
    if m := PAS_NOMME10.fullmatch(atome):
        noms, t = m.groups()
        if noms == "wait":
            return [], t, atome == entree
        canoniques = {touche.casefold(): touche for touche in cap.cles.values()}
        parties = noms.split("+")
        touches = list(dict.fromkeys(canoniques[k.casefold()] for k in parties if k.casefold() in canoniques))
        if touches:
            return touches, t, atome == entree and touches == parties
    if m := PAS_CLAVIER10.fullmatch(entree):
        codes, t = m.groups()
        touches = list(dict.fromkeys(cap.cles[c] for c in codes if c in cap.cles))
        if touches or codes == "-":
            return touches, t, codes == "-" or len(touches) == len(codes)
    return None


def compiler_macro10(texte, cap, largeur, hauteur, controles, *, lire=lire_macro10,
                     duree_defaut=4, minimum=800, maximum=1200, max_pas=8, clic_ms=35):
    plan = lire(texte)
    if plan is None:
        return None, False
    etapes = []
    strict = 4 <= len(plan) <= max_pas
    for entree in plan:
        if clavier := clavier_macro10(entree, cap):
            cles, t, legal = clavier
            strict &= legal
            etapes.append({"keys": cles, "buttons": [], "duration_ms": 50 * int(t or duree_defaut)})
        elif m := PAS_SOURIS10.fullmatch(entree):
            op, x, y, t = m.groups()
            autorise = {"m": "move", "c": "click", "l": "click", "r": "click", "d": "drag"}[op]
            if autorise not in cap.souris or (op == "r" and not re.search(r"right[- ]click|clic droit", controles, re.I)):
                strict = False
                continue
            duree = 50 * int(t or duree_defaut)
            bouton = [] if op == "m" else ["right" if op == "r" else "left"]
            impulsion = min(clic_ms, duree-15)
            etapes.append({"x": int(x), "y": int(y), "keys": [], "buttons": bouton,
                           "duration_ms": impulsion if op in "clr" else duree})
            if op in "clr":
                etapes.append({"keys": [], "buttons": [], "duration_ms": duree - impulsion})
        else:
            strict = False
    if not etapes:
        return None, False
    total = sum(e["duration_ms"] for e in etapes)
    if not minimum <= total <= maximum:
        strict = False
    gardes = []
    restant = maximum
    for e in etapes:
        if restant <= 0:
            break
        e = {**e, "duration_ms": min(e["duration_ms"], restant)}
        gardes.append(e)
        restant -= e["duration_ms"]
    while restant > maximum-minimum:
        dernier = gardes[-1]
        # Seuls les appuis clavier se prolongent. Ne jamais répéter un clic pour remplir.
        e = {"keys": dernier.get("keys", []), "buttons": [],
             "duration_ms": min(200, restant - (maximum-minimum))}
        gardes.append(e)
        restant -= e["duration_ms"]
    gardes.append({"keys": [], "buttons": [], "duration_ms": 0})
    if "sequence" in cap.outils:
        a = Action("sequence", grille_vers_pixels({"steps": gardes}, largeur, hauteur), {"phase": "vlm10"})
        return cap.verifier(a, largeur, hauteur), strict
    choix = next((e for e in gardes if e["keys"] or "x" in e), None)
    if not choix:
        return None, False
    if "x" in choix and choix["buttons"] and "click" in cap.souris:
        a = Action("click", grille_vers_pixels({"x": choix["x"], "y": choix["y"],
                                               "button": choix["buttons"][0]}, largeur, hauteur), {"phase":"vlm10"})
    elif "x" in choix and "move" in cap.souris:
        a = Action("move", grille_vers_pixels({"x": choix["x"], "y": choix["y"]}, largeur, hauteur), {"phase":"vlm10"})
    elif choix["keys"]:
        a = cap.profil.action(tuple(choix["keys"]), cap.outils, duree=choix["duration_ms"], phase="vlm10")
    else:
        a = None
    return cap.verifier(a, largeur, hauteur) if a else None, False


def macro_active10(action):
    return any(p.get("keys") or p.get("buttons") or "x" in p
               for p in action.params["steps"] if p.get("duration_ms", 0) > 0)


def miniature_diff10(jpeg):
    if jpeg:
        try:
            with Image.open(io.BytesIO(jpeg)) as im:
                im.draft("L", (96, 64))
                return im.convert("L").resize((64, 40), Image.Resampling.BOX)
        except (OSError, ValueError):
            pass
    return None


class AgentPhase10(Agent):
    """Un appel en arrière-plan, une seule macro active et un état par épisode."""
    def __init__(self, vlm=None, *, age_max=2.2, relance=True):
        super().__init__()
        if vlm is None:
            vlm = charger_backend10()
        self.vlm = vlm
        self.executant = ThreadPoolExecutor(max_workers=1) if vlm else None
        self.a_venir = None
        self.age_max = age_max
        self.relance_active = relance
        self.statistiques = Counter()
        self.latences_inference_ms = deque(maxlen=3000)
        self.latences_step_ms = deque(maxlen=5000)
        self.ages_ms = deque(maxlen=3000)
        self.ages_application_ms = deque(maxlen=3000)
        self.reponses_invalides = deque(maxlen=8)
        self.erreurs_vlm = deque(maxlen=8)
        self.etat_phase10()

    def etat_phase10(self):
        self.precedente = None
        self.precedent_visuel = None
        self.memoire = deque(maxlen=5)
        self.immo = 0
        self.degagements = 0
        self.reprise_attendue = False
        self.dernier_degagement = -99.
        self.derniere_action10 = None
        self.dernier_ordre10 = "none"
        self.cle_capacites = None
        self.cap = None
        self.derniere_image_envoyee = -99.
        self.macro_prete = None

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        if self.a_venir is not None and self.a_venir[-1].cancel():
            self.a_venir = None
        self.etat_phase10()
        self.statistiques["episodes"] += 1

    def _proposer10(self, jpg, precedent, cap, description, controles, memoire, stuck, duree):
        debut = perf_counter()
        image = vision_vlm10(jpg, precedent, cap.souris)
        prompt = prompt_vlm10(description, controles, cap, memoire, stuck, duree)
        retour = self.vlm(image, prompt, PREFILL10)
        return retour, (perf_counter() - debut) * 1000

    def _commander10(self, a):
        self.derniere_action10 = a
        if a.tool == "sequence":
            items = ["/".join(e.get("keys", ())) or ("pointer" if "x" in e or e.get("buttons") else "wait")
                     for e in a.params["steps"] if e.get("duration_ms", 0)]
            self.dernier_ordre10 = "+".join(dict.fromkeys(items))[:64]
        elif a.tool in ("click", "move"):
            self.dernier_ordre10 = a.tool
        elif a.tool == "press_key":
            self.dernier_ordre10 = a.params["key"]
        return a

    def _degager10(self, t, largeur, hauteur, cap):
        if not self.relance_active or self.immo < 3 or t - self.dernier_degagement < 4:
            return None
        if self.degagements >= 3:
            return None
        action = None
        if cap.redemarrage:
            touche = cap.redemarrage[self.degagements % len(cap.redemarrage)]
            if "sequence" in cap.outils:
                action = Action("sequence", {"steps": [{"keys": [touche], "duration_ms":90},
                       {"keys": [], "duration_ms":100}, {"keys": [touche], "duration_ms":90},
                       {"keys": [], "duration_ms":0}]}, {"phase":"unstick10"})
            else:
                action = cap.profil.action((touche,), cap.outils, duree=100, phase="unstick10")
        elif cap.clic_demarrage and "click" in cap.souris:
            action = Action("click", {"x": largeur//2, "y": hauteur//2, "button":"left"}, {"phase":"unstick10"})
        if action is not None and cap.verifier(action, largeur, hauteur):
            self.degagements += 1
            self.reprise_attendue = True
            self.dernier_degagement = t
            self.statistiques["unstick"] += 1
            return action
        return None

    def step(self, obs, tools):
        debut = perf_counter()
        try:
            return self._step10(obs, tools, debut)
        finally:
            self.derniere_latence_ms = (perf_counter()-debut)*1000
            self.latences_step_ms.append(self.derniere_latence_ms)

    def _step10(self, obs, tools, debut):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour += 1
        self.dernier_temps = t = float(obs.elapsed_s)
        largeur, hauteur = int(obs.info.get("width",1600)), int(obs.info.get("height",1000))
        description, controles = str(obs.info.get("description","")), str(obs.info.get("controls",""))
        cle = (description, controles, tuple((a.name, a.parameters.get("properties", {})
                     .get("key", {}).get("enum", ())) for a in (tools or ())))
        if self.cle_capacites != cle:
            self.cle_capacites, self.cap = cle, capacites_vlm10(controles, description, tools)
        cap = self.cap
        reste = max(0., float(obs.program_left_s))
        ack = obs.last_action
        precedent = self.derniere_action10
        self.statistiques["decisions"] += 1
        held = obs.held or {}
        tangible = bool(held.get("keys") or held.get("buttons"))
        if tangible:
            self.statistiques["captures_entrees_maintenues"] += 1
        if precedent is not None and precedent.tool == "sequence" and precedent.meta.get("phase") == "vlm10":
            self.statistiques["macros_accusees"] += ack.get("ok") is True
            self.statistiques["refus"] += ack.get("ok") is False
            if ack.get("ok") is True and macro_active10(precedent):
                self.statistiques["macros_actives_accusees"] += 1
        visuel = miniature_diff10(obs.image)
        if self.precedent_visuel is not None and visuel is not None:
            diff = ImageStat.Stat(ImageChops.difference(visuel, self.precedent_visuel)).mean[0]/255.
            self.immo = self.immo + 1 if diff < STUCK_MIN10 else 0
            if diff >= .022 and self.reprise_attendue:
                self.statistiques["changement_apres_unstick"] += 1
                self.reprise_attendue = False
            if precedent is not None and (precedent.tool not in ("skip","wait") or tangible):
                self.memoire.append(f"{self.dernier_ordre10}>{100*diff:.1f}%")
        self.precedent_visuel = visuel
        avant = self.precedente
        self.precedente = obs.image
        decis = None
        if self.a_venir is not None:
            generation, depart_obs, depart, futur = self.a_venir
            if futur.done():
                self.a_venir = None
                try:
                    brut, ms = futur.result()
                    self.statistiques["reponses"] += 1
                    self.latences_inference_ms.append(ms)
                    age = max(t-depart_obs, debut-depart)
                    self.ages_ms.append(1000*age)
                    if generation == self.index_partie and age <= self.age_max:
                        self.statistiques["reponses_fraiches"] += 1
                        macro, syntaxe = compiler_macro10(brut, cap, largeur, hauteur, controles)
                        self.statistiques["macros_strictes"] += syntaxe
                        self.statistiques["macros_compilees"] += macro is not None and macro.tool == "sequence"
                        if macro is not None:
                            self.macro_prete = macro, depart_obs, depart
                        if not syntaxe:
                            self.reponses_invalides.append(str(brut)[:180])
                    else:
                        self.statistiques["conseils_perimes"] += 1
                except (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError) as exc:
                    self.statistiques["erreurs_inference"] += 1
                    self.erreurs_vlm.append(f"{type(exc).__name__} {exc}"[:240])
        if self.macro_prete is not None:
            macro, origine_obs, origine = self.macro_prete
            if max(t-origine_obs, debut-origine) > self.age_max:
                self.macro_prete = None
                self.statistiques["macros_expirees_en_file"] += 1
            elif reste <= .18:
                decis, self.macro_prete = macro, None
                self.ages_application_ms.append(1000 * max(t-origine_obs, debut-origine))
        if decis is not None:
            self.statistiques["macros_emises"] += decis.tool == "sequence"
            self.statistiques["macros_actives_emises"] += decis.tool == "sequence" and macro_active10(decis)
            return self._commander10(decis)
        precedent_ms = self.latences_inference_ms[-1] if self.latences_inference_ms else 660.
        anticipation = min(1.3, max(.30, precedent_ms / 1000 + .22))
        if (self.a_venir is None and self.macro_prete is None and self.executant is not None and obs.image
                and reste <= anticipation and t - self.derniere_image_envoyee >= .055):
            futur = self.executant.submit(self._proposer10, obs.image, avant, cap,
                                           description, controles, tuple(self.memoire),
                                           self.immo >= 3, reste)
            self.a_venir = self.index_partie, t, debut, futur
            self.derniere_image_envoyee = t
            self.statistiques["demandes"] += 1
        if reste <= .06 and (action := self._degager10(t, largeur, hauteur, cap)):
            return self._commander10(action)
        if "skip" in cap.outils:
            self.statistiques["continuites" if reste > .0 or tangible else "vides"] += 1
            return self._commander10(Action("skip", {}, {"phase":"continuite10" if reste > .0 else "attente10"}))
        if "wait" in cap.outils:
            return self._commander10(Action("wait", {"duration_ms": 60}, {"phase":"attente10"}))
        return self._commander10(Action("skip", {}))
