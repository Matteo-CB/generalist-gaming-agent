"""Phase 22 visual player with life recovery and an incremental ten-minute playbook."""
from __future__ import annotations

import io
import json
import re
import threading
from collections import deque
from dataclasses import replace
from statistics import median
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from agent.memoire22 import Memoire22, Reprise22, commande_test22, empreinte22, nombre22, signature22
from agent.perception22 import (VUES22, Mouvement22, Scene22, Suivi22, analyse22, marquer22,
                                 quadriller22, souris22, touches_intervalle22, viseur22)
from agent.phase21 import (ACTEUR21, CANDIDAT21, COACH21, COACH_ECART21, COACH_MIN21,
                           COACH_PERIME21, COMMANDES21, COTE21, FIGE21, IMAGES_S21, LETTRE21, MEME_ECRAN21, MODELE21,
                           MOTS_TOUCHES21, OUVERTURE21, PATIENCE21, PETIT21, RUPTURE21, SONDER21, SONDES21, URL21,
                           AgentPhase21, Client21, Coach21, Ecran21, candidats21, compiler21, ecrire21, lire21, touche21)
from agent.protocole import Action


ENGAGE_VIF22 = .5            # seconds of a program the next reply may not cut when the scene is busy
VIF22 = 3                    # things moving on their own that make a scene busy
DANGER22 = 1.                # seconds before a contact that make it busy too
URGENCE22 = .5               # seconds before a contact that cut the running program at once
COTE_VIF22 = 768             # long side of the actor's picture in fast play (fewer picture tokens, sooner reply)
COTE_COACH22 = 640           # long side of the coach's older pictures; its last one keeps COTE21
ANIME22 = 40                 # changed cells (of 1000) of a scene in fast play
COACH_JETONS22 = 280
ACTEUR_JETONS22 = 64
ACTEUR_DELAI22 = 8.          # seconds an actor request may take before it is dropped
COACH_DELAI22 = 45.
PANNES22 = 3                 # failed requests in a row after which the model is left alone for a while
PAUSE_MAX22 = 20.            # game seconds of that pause at most
SONDAGE_S22 = 2.             # game seconds of play during which the keys the brief names are tried one by one
SONDAGE_MS22 = 250
PATIENCE_SORTIE22 = 5.       # seconds a remembered exit is replayed on its menu before the model takes over
ECRANS22 = 12                # menu screens remembered
PREUVES22 = 3                # signs of play on a screen taken for a menu that clear it for good
VIE22 = 3.                   # seconds of play before a menu coming back counts as a life lost
MORT_ECART22 = 8.            # two ends of life closer than this are one
SECOURS_S22 = 35.            # seconds without gain nor new screen before the optional sweep
SECOURS_DUREE22 = 6.
DIRECTIONS_CLAVIER22 = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s")
SONDABLES22 = (*DIRECTIONS_CLAVIER22, "Space")
TOUCHES_TEST22 = {*SONDABLES22, "Enter", "e", "r", "z", "x", "1", "2", "3", "4"}
INTERDITES_TEST22 = {"escape", "p", "m", "q", "tab", *(f"f{n}" for n in range(1,13))}
POINTEUR_TEST22 = {"clic", "clics", "glisser", "viser", "molette"}
RISQUE22 = re.compile(r"restart|reset|pause|quit|exit|menu|give up|surrender")
CHAMP22 = re.compile(r"^[ \t]*(STATE|SCREEN|SCORE|DIED|MECHANIC|LEARNED|BEST_STRAT|TEST|PLAN)[ \t]*:[ \t]*(.*)$",
                     re.I | re.M)
VIDE_CHAMP22 = {"", "none", "n/a", "nothing", "-", "?", "unknown", "no"}
PREFIXE_COMMANDE22 = re.compile(r"^(?:(?:cmd|commands?|action)[ \t]*:[ \t]*|[-*][ \t]+)", re.I)

_COMBO21 = "  hold w+Mouse 610 340 600; hold d+Mouse 650 330\n"
_SUIVRE21 = "- Follow the brief, the controls, and the NOTES from your coach."
COMMANDES22 = COMMANDES21.replace("; the faint magenta lines and labels mark every 100 units", "").replace(
    _COMBO21, _COMBO21+"  move 420 560; tap 2          (point at a spot, then press "
    "the key that acts there: place, build, craft, use)\n")
ACTEUR22 = ACTEUR21.replace(COMMANDES21, COMMANDES22).replace(
    _SUIVRE21, "- Follow the brief, controls and playbook. Observed control effects (use as hints; re-verify if behavior changes). "
    "EXPLORATION is where you are and what is left to try, "
    "PROVEN lists inputs used when the score rose. NEVER_DO lists causes of death.\n"
    "- When the same screens keep coming back, go where EXPLORATION says you have not been.\n"
    "- If TEST is shown and you are not in immediate danger, run its exact command once to test it.\n"
    '- NEVER repeat commands listed under "no effect on this screen".').replace(
    "- The magenta grid lines are a coordinate aid, not part of the game.\n", "")
ACTEUR_PLUS22 = ACTEUR22.replace("Reply with ONE line of commands and nothing else.",
                                 "Use the response format specified in the current request.")
LEGENDE22 = ("Marks on the screenshot (not part of the game): cyan frame = what your keys move; amber frame and "
             "arrow = moving on its own, the arrow points where it is going; green line = a counter that just changed.")
COACH22 = COACH21.replace(
    "SCORE: the score, money or level shown, or ?", "SCORE: the main score or money shown, as a number alone, or ?\n"
    "DIED: what ended the last life or the game, in a few words, or none").replace(
    "for the next 30 seconds", "for the next 20 seconds").replace(
    "Reflect like a coach", "You are also given what this game taught so far: build on it, do not repeat it. "
    "Reflect like a coach")
COACH_INCREMENTAL22 = (
    "Update the persistent playbook using visible evidence. Preserve useful earlier rules. "
    "One line per field: STATE: menu|playing|over; SCORE: number alone or ?; "
    "MECHANIC: one newly confirmed rule or none; BEST_STRAT: strategy behind a new record or none; "
    "DIED: visible cause of the last death or none; TEST: one concrete command and its expected visible effect "
    "within ten seconds, or none; PLAN: concrete actions for the next twenty seconds. "
    "Only propose TEST when allowed. Format: exact DSL command => expected evidence. "
    "Use tap KEY, hold KEY 400, click X Y, or move X Y; tap KEY. At most 1000 ms, no prose before =>. "
    "Never repeat a refuted test or infer the score from a timer. When given pre-death frames, "
    "read SCORE and STATE only from NOW."
)
assert COMMANDES22 != COMMANDES21 and ACTEUR22 != ACTEUR21 and "DIED" in COACH22


def touches_brief22(controles):
    """The keys the controls text names, in its order: letters, digits, arrows, Space, Enter."""
    texte = controles or ""
    bas = texte.lower()
    touches = []
    if re.search(r"\bwasd\b|\bw\s*[/,]?\s*a\s*[/,]?\s*s\s*[/,]?\s*d\b", bas):
        touches += ["w", "a", "s", "d"]
    if "arrow" in bas or re.search("[←→↑↓]", texte):
        nommees = [n for mot, n in (("left", "ArrowLeft"), ("right", "ArrowRight"), ("up", "ArrowUp"),
                                    ("down", "ArrowDown")) if re.search(rf"\b{mot}\b", bas)]
        touches += nommees if len(nommees) >= 2 else ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
    touches += [n for mot, n in MOTS_TOUCHES21.items() if re.search(rf"\b{mot}\b", bas)]
    for a, b in re.findall(r"(?<![\w.])(\d)\s*(?:-|–|to)\s*(\d)(?![\w.])", bas):
        touches += [str(k) for k in range(int(a), int(b)+1)]
    touches += re.findall(r"(?<![\w.,])(\d)(?![\w.,%])", texte)
    touches += [l.lower() for l in LETTRE21.findall(texte)
                if l not in "AI" or re.search(rf"\b(press|key)\s+{l}\b", texte)]
    return list(dict.fromkeys(touches))[:14]


def risquees22(controles):
    """The keys the controls text ties to restarting, pausing or leaving: never tried blindly."""
    touches = []
    for phrase in re.split(r"(?<=[.;])\s+", controles or ""):
        if RISQUE22.search(phrase.lower()):
            touches += touches_brief22(phrase)
    return set(touches)


def tenues22(ops):
    """The keys a program held, when it held one set of keys and nothing else: () for none, None when the
    program mixed inputs and no effect can be credited to a key."""
    ensembles = {frozenset(o.touches) for o in ops or () if o.touches}
    souris = any(o.nom in ("clic", "clics", "glisser", "molette") or o.boutons for o in ops or ())
    if not ensembles:
        return None if souris else ()
    if len(ensembles) > 1 or souris:
        return None
    return tuple(sorted(next(iter(ensembles))))


def extraire_commande22(reponse, coupe=False, *, reflexion=False):
    """Prefer the last valid CMD line, then a valid direct line without prose or fences."""
    lignes = [(i, l.strip()) for i, l in enumerate(reponse.splitlines())
              if l.strip() and not l.strip().startswith(("```", "~~~"))]
    if not lignes:
        return ""
    explicites, directes = [], []
    for i, ligne in lignes:
        ligne = re.sub(r"^[-*][ \t]+", "", ligne).strip("`* ")
        if re.match(r"^THINK[ \t]*:", ligne, re.I):
            continue
        groupe = explicites if re.match(r"^CMD[ \t]*:", ligne, re.I) else directes
        groupe.append((i, PREFIXE_COMMANDE22.sub("", ligne).strip("`* ")))
    for i, commande in [*reversed(explicites), *(reversed(directes) if reflexion else directes)]:
        if coupe and i == lignes[-1][0]:
            commande = re.split(r"[;|]", commande)
            commande = "; ".join(commande[:-1]) if len(commande) > 1 else (
                commande[0] if not reflexion else "")
        ops = lire21(commande)
        if ops:
            return ecrire21(ops[:5] if reflexion else ops)
    return ""


def lire_reflexion22(reponse, coupe=False):
    return extraire_commande22(reponse, coupe, reflexion=True)


def champs_coach22(texte):
    """Parse fields without crossing lines, including embedded labels on malformed replies."""
    champs, rejets = {}, 0
    correspondances = list(CHAMP22.finditer(texte))
    for i, champ in enumerate(correspondances):
        nom, valeur = champ[1].upper(), champ[2].strip()
        autre_champ = CHAMP22.match(valeur)
        if nom == "DIED" and (autre_champ or not valeur and i+1 < len(correspondances)):
            rejets += 1
        if not autre_champ and valeur.casefold().strip(" .") not in VIDE_CHAMP22:
            champs[nom] = valeur
    return champs, rejets


def normaliser_test22(commande):
    """Normalize overlooked DSL shorthand while bounding a probe's held input."""
    parties = []
    for fragment in commande.split(";"):
        fragment = re.sub(r"^press[ \t]+", "tap ", fragment.strip(), flags=re.I)
        if re.fullmatch(r"[a-z0-9]+(?:\+[a-z0-9]+)*", fragment, re.I):
            touches = [touche21(t) for t in fragment.split("+")]
            if all(touches):
                fragment = f"hold {'+'.join(touches)} 400" if len(touches) > 1 else f"tap {touches[0]}"
        ops = lire21(fragment)
        if len(ops) != 1 or ops[0].nom not in {"appui", "tenir", "clic", "viser"}:
            return []
        op = ops[0]
        if op.nom in {"tenir", "viser"} and op.ms is not None and op.ms > 1000:
            op = replace(op, ms=800 if op.ms > 1500 else 1000)
        elif op.nom == "tenir" and op.ms is None:
            op = replace(op, ms=400)
        elif op.nom == "appui" and op.n != 1:
            op = replace(op, n=1)
        parties.append(op)
    if len(parties) > 2 or len(parties) == 2 and (parties[0].nom, parties[1].nom) != ("viser", "appui"):
        return []
    if len(parties) == 2 and parties[0].ms and parties[0].ms > 850:
        parties[0] = replace(parties[0], ms=800)
    return parties


class Client22(Client21):
    """The local model server, reached directly whatever proxy the notebook's environment names."""

    def __init__(self, url=URL21, modele=MODELE21, ouvrir=None):
        super().__init__(url, modele, ouvrir or build_opener(ProxyHandler({})).open)

    def demander22(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        """(reply, whether the token limit cut it)."""
        bloc = lambda text: {"type": "text", "text": text}
        vues = list(map(self._image, images))
        if isinstance(texte, tuple):
            fixe, memoire, variable = texte
            contenu = [bloc(fixe), bloc(memoire), *vues, bloc(variable)]
        else:
            contenu = [*vues, bloc(texte)]
        corps = {"model": self.modele, "max_tokens": int(jetons), "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True,
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": contenu}]}
        role = "calm" if ligne == "plan" else "actor" if ligne else "coach"
        requete = Request(self.url, data=json.dumps(corps).encode(),
                          headers={"Content-Type": "application/json", "X-GGA-Phase22-Role": role})
        with self.ouvrir(requete, timeout=ACTEUR_DELAI22 if ligne else COACH_DELAI22) as reponse:
            choix = json.loads(reponse.read())["choices"][0]
        message = choix.get("message") or {}
        texte = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", texte).strip(), choix.get("finish_reason") == "length"

    def demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        return self.demander22(systeme, images, texte, jetons, ligne=ligne, temperature=temperature)[0]


class Coach22(Coach21):
    def lancer(self, partie, t, systeme, images, texte, *, vie=None, autopsie=False, jetons=COACH_JETONS22):
        boite = {"vie": vie, "autopsie": autopsie, "partie": partie, "t": t, "texte": "", "erreur": None, "ms": None}

        def travail():
            debut = perf_counter()
            try:
                boite["texte"] = self.client.demander(systeme, images, texte, jetons, ligne=False)
            except Exception as erreur:
                boite["erreur"] = f"{type(erreur).__name__}: {erreur}"[:160]
            boite["ms"] = (perf_counter()-debut)*1000

        self.boite, self.fil = boite, threading.Thread(target=travail, daemon=True)
        self.fil.start()


class AgentPhase22(AgentPhase21):
    """`marques`: the last moves drawn on the actor's picture. `sondage`: the brief's keys tried one by one when
    play starts. `carte`: the map of screens. `secours_code`: a scripted sweep when nothing has paid nor opened
    for SECOURS_S22 seconds. Each can be switched off to measure what it brings."""

    def __init__(self, client=None, *, marques=False, sondage=True, carte=True, secours_code=False,
                 prefixe=True, redemarrages=True, deux_vues=True, sondage_prudent=True,
                 memoire_incrementale=True, images_a20=True, preset="22-top",
                 reflexion_calme=False, coach_adaptatif=False, visee_clic=False, fenetre_vues_large=False,
                 degel_boucle=False, feedback_causal=False, cadence_arcade=False, garde_latence_vues=False):
        if preset not in ("22-top", "22-plus"):
            raise ValueError(f"Unknown Phase 22 preset: {preset}")
        plus = preset == "22-plus"
        self.reflexion_calme, self.coach_adaptatif = plus or reflexion_calme, plus or coach_adaptatif
        self.visee_clic, self.fenetre_vues_large = plus or visee_clic, plus or fenetre_vues_large
        self.degel_boucle, self.feedback_causal = plus or degel_boucle, plus or feedback_causal
        self.cadence_arcade, self.garde_latence_vues = plus or cadence_arcade, plus or garde_latence_vues
        self.marques, self.sondage, self.avec_carte, self.secours_code = marques, sondage, carte, secours_code
        self.prefixe, self.redemarrages, self.deux_vues = prefixe, redemarrages, deux_vues
        self.sondage_prudent, self.memoire_incrementale = sondage_prudent, memoire_incrementale
        self.images_a20 = images_a20
        super().__init__(client or Client22())
        self.coach = Coach22(self.client)
        for nom in ("sondages22", "menus22", "morts22", "disjoncteur22", "coupes22", "secours22", "vues_vives22",
                    "urgences22", "sorties_rejouees22", "deux_vues22", "reponse_vide",
                    "died_rejetes22", "degel_boucle22"):
            self.statistiques.setdefault(nom, 0)

    def _nouvelle(self):
        super()._nouvelle()
        self.mouvement, self.suivi, self.memoire, self.scene = Mouvement22(), Suivi22(), Memoire22(), Scene22()
        self.ecrans = []                          # {"ecran", "sortie": (ops, game area) or None, "refute", "genre"}
        self.menu, self.menu_t, self.preuves, self.dernier_choix = None, 0., 0, None
        self.ecran_vu = self.ecran_coach = None
        self.plan, self.etat_coach = "", ""
        self.jeu_t = None                         # game time when play began
        self.en_game_over = False
        self.ecran_over22 = None
        self.depart_over22 = False
        self.issue_menu22 = None
        self.echecs_menu22 = {}
        self.latences_acteur22 = deque(maxlen=6)
        self.touches_brief, self.directions, self.sondes_touches = [], [], []
        self.bouge_fenetre, self.zone_vue, self.cle_vue = False, None, None
        self.engage_debut = -1.
        self.rupture_t, self.mort_t, self.autopsie = -10., -10., None
        self.pannes, self.pause_modele = 0, -1.
        self.secours_t, self.secours_i = None, 0
        self.reprise = Reprise22()
        self.causes_reprise = {}
        self.vie = 0
        self.dernier_reload = None
        self.vues_autopsie = ()
        self.camera_recente = deque(maxlen=2)
        self.sondage_t, self.sondages_vus = None, set()
        self.bloc_fixe = None
        self.bloc_memoire, self.etat_memoire = None, None
        self.avec_souris = False
        self.risques22 = set()
        self.temps_calmes22 = deque(maxlen=3)
        self.preuve_jeu_t22 = -10.
        self.cible_emise22 = False
        self.cible_vue22 = None
        self.dt_vues22 = deque(maxlen=64)
        self.appels_calmes22 = 0
        self.rupture_plan22 = 0
        self.coach_demarrages22 = 0
        self.coach_ecran_t22 = 0.
        self.coach_stagnation22 = None
        self.coach_menu22 = set()
        self.raisons_coach22 = {}

    # ---- one decision ----
    def step(self, obs, tools):
        try:
            action = self._decider(obs)
        except Exception as erreur:
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            action = Action("skip", {}, {"phase22": "erreur"})
        self.statistiques["decisions"] += 1
        return action

    def _decider(self, obs):
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        info = getattr(obs, "info", None) or {}
        retour = getattr(obs, "last_action", None) or {}
        brief = str(info.get("description", ""))
        relance = any(d.get("code") in ("reload", "relaunch") for d in retour.get("dropped") or ())
        if ((relance and not self.redemarrages) or t < self.dernier_t-.5 or (t == self.dernier_t and not retour and self.pas)
                or (self.brief is not None and brief != self.brief)):
            self._nouvelle()
        if self.redemarrages and relance and self.pas:
            # A browser recovery inside an episode invalidates coordinates, not episode knowledge.
            rotation = retour.get("received_frame")
            if rotation is None:
                rotation = t
            if rotation != self.dernier_reload:
                self._fin_de_vie(t, signal="sdk_reload")
                self.dernier_reload = rotation
        self.brief, self.dernier_t = brief, t
        image = Image.open(io.BytesIO(obs.image)).convert("RGB")
        largeur, hauteur = int(info.get("width") or image.size[0]), int(info.get("height") or image.size[1])
        if not self.pas:
            controles = str(info.get("controls", ""))
            self.avec_souris = souris22(controles)
            self.candidats = candidats21(controles)
            self.touches_brief = touches_brief22(controles)
            self.directions = [k for k in self.touches_brief if k in DIRECTIONS_CLAVIER22]
            risquees = self.risques22 = risquees22(controles)
            self.sondes_touches = [k for k in self.touches_brief if k in SONDABLES22 and k not in risquees]

        # movement is read on the game area, not on the page around it; when that area grows the two frames
        # are not of the same place and nothing is concluded from them
        self.cadre.voir(image, largeur, hauteur)
        petit = analyse22(image, self.cadre.image)
        if self.cadre.image != self.zone_vue and self.pas:
            self.mouvement.avant, scene = petit, Scene22(delta=0.)
        else:
            scene = self.mouvement.voir(petit)
        self.zone_vue, self.scene = self.cadre.image, scene
        delta = scene.delta
        self.camera_recente.append(scene.camera)
        empreinte = None
        if self.avec_carte or self.redemarrages:
            empreinte = empreinte22(Image.fromarray(petit.astype(np.uint8)))
        if self.redemarrages and not relance:
            actif = (self.jeu_t is not None and
                     (self.suivi.avatar is not None or scene.bouge and any(
                         e["mode"] == "acteur" and e["ops"] for e in self.journal)))
            carte = self.memoire.carte
            retour_direct = len(carte.noeuds) <= 1 or carte.defile(t)
            signal = self.reprise.voir(t, petit, empreinte, delta, actif, RUPTURE21,
                                       menu=self.menu is not None or self.etat_coach in ("menu","over"),
                                       retour_direct=retour_direct)
            if signal:
                self._fin_de_vie(t, signal=signal)
                self.mouvement.avant = petit
                delta = 0.
        # Attribution uses the application frame, not the time the model proposed the command.
        tourne, tenues, applique = self._intervalle22(obs, t, retour)
        self.suivi.voir(scene, tenues, t)
        if tourne is not None and self.pas:
            tourne["change"] = max(tourne["change"] or 0., delta)
            tourne["actif"] = max(tourne["actif"], 1. if scene.bouge else 0.)
            if scene.compteur and tourne["ops"] and self.menu is None:   # a menu's buttons are not counters
                self.memoire.compteur(t, tourne["ops"], tourne["sig"])
        if self.memoire_incrementale:
            self.memoire.verifier_test(t, tourne if applique else None)
        if self.suivant is not None:
            self._clore(self.en_cours)
            self.en_cours, self.suivant = self.suivant, None
            self.latence = min(1.5, max(.2, .7*self.latence+.3*(t-self.en_cours["t"])))
            self.engage_debut, self.engage_fin = t, t+self.en_cours["engage"]
            cadre_application = retour.get("frame")
            self.en_cours["appliquee"] = (retour.get("ok", True) and not retour.get("notice")
                                          and not retour.get("dropped"))
            self.en_cours["applique_t"] = (cadre_application/(info.get("fps") or IMAGES_S21)
                                           if isinstance(cadre_application, int) else t)
        self.bouge_fenetre = self.bouge_fenetre or scene.bouge
        if delta > RUPTURE21 and self.pas:
            self.rupture_t = self.coach_ecran_t22 = t
        cle = 0
        if self.avec_carte:
            cle = self.memoire.carte.voir(empreinte, t,
                                          tourne["sig"] if tourne is not None else "")["id"]
            if cle != self.cle_vue:
                self.coach_ecran_t22 = t
                self.suivi.ecran()                # "this key does nothing" was true of the screen left behind
            self.cle_vue = cle
        self._effet_menu22(t, retour, cle, delta)
        refus = self._refus(retour)
        if isinstance(retour.get("wall_latency_s"), (int, float)):
            self.ages_application_ms.append(retour["wall_latency_s"]*1000)
        self.images.append((t, obs.image))
        self.pas += 1
        if self.visee_clic:
            self._observer_cible22(obs, retour, t, delta > RUPTURE21 or relance)
        self.ecran_vu = Ecran21(image)
        self._conseiller22(info, t, delta, refus, cle)
        if self.feedback_causal and tourne and self.memoire.lectures:
            lecture_t, score = self.memoire.lectures[-1]
            score_avant = tourne.get("score_avant")
            if score_avant is not None and lecture_t > tourne["t"]:
                tourne["score_delta"] = score-score_avant

        contact = self.suivi.contact(t)
        mobiles = self.suivi.mobiles(t)
        if self.reflexion_calme:
            mouvement_attribue = (applique and tourne is not None and tourne["mode"] == "acteur"
                                  and not self._inactif22() and not refus
                                  and scene.bouge and not scene.camera and .0008 <= delta <= .12
                                  and self.rupture_t < t and not self.memoire.carte.defile(t))
            danger = (scene.camera or bool(self.suivi.autonomes(t, mouvement_attribue)) or contact is not None
                      or delta > RUPTURE21 or self.memoire.carte.defile(t) or delta > .004 and not applique)
            if mouvement_attribue and not danger:
                self.preuve_jeu_t22 = t
            self.temps_calmes22.append(not danger)
            if (danger and self.en_cours and self.en_cours.get("reflexion")
                    and (t < self.engage_fin or self.en_cours["ouvert"] or getattr(obs,"program_left_s",0.))):
                self._clore(self.en_cours)
                self.en_cours = self.suivant = None
                self.engage_fin = -1.
                self.rupture_plan22 += 1
                return Action("wait", {"duration_ms":50,"release_inputs":True}, {"phase22":"plan_interrompu"})
        depart = self._menus(t)
        if self.autopsie is not None:
            self._conseiller22(info, t, delta, refus, cle, recevoir=False)
        if depart is not None:
            self.temps_calmes22.clear()
            return self._hors_journal22(depart, largeur, hauteur, t, cle)
        if self.jeu_t is None and not self._inactif22():
            self.jeu_t = t
        # the timed part of the running program goes to its end; sooner when the scene is busy, and not at all
        # when something is about to reach the avatar
        vif = len(mobiles) >= VIF22 or (contact is not None and contact < DANGER22)
        urgent = contact is not None and contact < URGENCE22
        fin = min(self.engage_fin, self.engage_debut+ENGAGE_VIF22) if vif else self.engage_fin
        if self.en_cours is not None and t+self.latence < fin-.05 and delta <= RUPTURE21 and not refus:
            if not urgent:
                self.statistiques["engages21"] += 1
                return Action("skip", {}, {"phase22": "engage"})
            self.statistiques["urgences22"] += 1

        self.fige = self.fige+1 if not self.bouge_fenetre else 0
        self.bouge_fenetre = False
        sonde, secours = self._sonder(t), self._secours(t)
        if sonde:
            mode, texte = "sondage", sonde
        elif secours:
            mode, texte = "secours", secours
        elif not self.sondage_prudent and self.fige >= SONDER21 and self.fige % 2 == 0:
            mode, texte = "sonde", SONDES21[self.sonde % len(SONDES21)]
            self.sonde += 1
            self.statistiques["sondes21"] += 1
        elif t < self.pause_modele:
            return Action("skip", {}, {"phase22": "pause_inference"})
        else:
            mode, texte = "acteur", self._acteur22(image, info, t, refus, cle, vif)
        if texte is None:
            return Action("skip", {}, {"phase22": "inference_indisponible"})
        ops = lire21(texte)
        if mode == "acteur":
            if ops:
                self.statistiques["macros_strictes"] += 1
                self.reponses_valides = (self.reponses_valides+[texte[:120]])[-12:]
            else:
                self.statistiques["vides21"] += 1
                self.reponses_invalides = (self.reponses_invalides+[texte[:120]])[-12:]
                ops, mode = self._repli22(cle)
            if self._inactif22() and ecrire21(ops) in self.echecs_menu22.get(cle, ()):
                ops, mode = self._alternative22(cle), "alternative"
        return self._envoyer(ops, mode, largeur, hauteur, t, cle,
                             reflexion=mode == "acteur" and self._jeu_calme22(t))

    def _intervalle22(self, obs, t, retour):
        avant = self.images[-1][0] if self.images else t
        fps = (getattr(obs, "info", None) or {}).get("fps") or IMAGES_S21
        frame = getattr(obs, "frame", None)
        application = retour.get("frame")
        accepte = retour.get("ok", True) and not retour.get("notice") and not retour.get("dropped")
        nouveau = (accepte and self.suivant is not None and isinstance(application, int)
                   and frame is not None and application < frame and bool(self.suivant["prog"]))
        tourne = self.suivant if nouveau else self.en_cours
        if tourne is None or not tourne.get("appliquee", True):
            return None, (), False
        application = application/fps if nouveau else tourne.get("applique_t", self.engage_debut)
        prog = getattr(obs, "program", ()) or ()
        if prog and frame is not None:
            touches = touches_intervalle22(prog, round(avant*fps), frame)
            if touches:
                return tourne, touches, True
        action = tourne.get("action")
        if action is None:
            touches = tenues22(tourne["prog"])
            return tourne, touches, bool(touches)
        debut, fin = (max(0, round((quand-application)*fps)) for quand in (avant, t))
        if action.tool == "sequence":
            etapes, depart = [], 0
            for etape in action.params["steps"]:
                arrivee = depart+etape["duration_frames"]
                etapes.append({**etape, "start_frame": depart, "end_frame": arrivee})
                depart = arrivee
            touches = touches_intervalle22(etapes, debut, fin)
            interagit = touches is None or any(
                op.nom == "viser" for op in tourne["prog"]) and debut < depart
            return tourne, touches, bool(touches) or interagit
        if action.tool == "hold_keys":
            touches = tuple(action.params["keys"]) if debut < action.params["duration_ms"]*fps/1000 else ()
            return tourne, touches, bool(touches and fin > debut)
        if action.tool == "press_key" and debut == 0 < fin:
            return tourne, (action.params["key"],), True
        if action.tool in {"click", "move", "drag", "scroll"} and debut == 0 < fin:
            return tourne, None, True
        return tourne, (), False

    def _inactif22(self):
        return self.menu is not None or self.en_game_over or self.etat_coach in ("menu", "over")

    def _repetitions22(self, cle):
        commandes = [e for e in self.journal if e["cle"] == cle and e["ops"] and e["change"] is not None]
        if not commandes:
            return 0
        derniere = commande_test22(commandes[-1]["cmd"])
        compte = 0
        for e in reversed(commandes):
            if commande_test22(e["cmd"]) != derniere or e["change"] >= .008:
                break
            compte += 1
        return compte

    def _commande_vaincue22(self, cle, ops):
        signature = commande_test22(ecrire21(ops))
        return bool(signature) and any(
            signature == commande_test22(cmd) for cmd in self.memoire.sans_effet.get(cle, {}))

    def _alternative22(self, cle):
        essayees = {e["sig"] for e in self.journal if e["cle"] == cle and e["sig"]}
        noeud = self.memoire.carte.ici
        if noeud and noeud["id"] == cle:
            essayees.update(noeud["essais"])
        touches = ("Enter", "Space", *self.touches_brief) if self._inactif22() else self.touches_brief
        for touche in dict.fromkeys(touches):
            ops = lire21(f"tap {touche}")
            if (touche not in self.risques22 and touche.casefold() not in INTERDITES_TEST22
                    and signature22(ops) not in essayees and not self._commande_vaincue22(cle, ops)):
                return ops
        return lire21("wait 150")

    def _repli22(self, cle):
        ops = self._dernier_bon() if self.fige < 3 else []
        if self.degel_boucle and (
                self._repetitions22(cle) >= 2 or self._boucle() or self._commande_vaincue22(cle, ops)):
            return self._alternative22(cle), "alternative"
        self.statistiques["repetes21"] += bool(ops)
        return ops, "repete"

    def _effet_menu22(self, t, retour, cle, delta):
        if self.issue_menu22 is None:
            return
        emission, lieu, commande = self.issue_menu22
        if t <= emission:
            return
        self.issue_menu22 = None
        if self._inactif22() and delta < FIGE21 and retour.get("ok", True) and not retour.get("notice"):
            self.memoire.inutile(lieu, commande)
            self.echecs_menu22.setdefault(cle, set()).add(commande)

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle, *, reflexion=False):
        action, engage, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, self.cadre.ecran,
                                                   self.sequence)
        self.dernier_outil = action.tool
        if self.visee_clic:
            self.cible_emise22 = action.tool != "skip" and any(o.nom in POINTEUR_TEST22-{"molette"} for o in ops)
        cmd, sig = ecrire21(ops) or "skip", signature22(ops)
        entree = {"t": t, "cmd": cmd, "change": None, "actif": 0., "cle": cle if ops else None,
                  "ops": ops if mode in ("acteur", "repete") and ops else None, "prog": ops, "sig": sig,
                  "engage": engage, "mode": mode, "cadre": self.cadre.ecran, "reflexion": reflexion,
                  "action": action, "score_avant": self.memoire.lectures[-1][1] if self.memoire.lectures else None,
                  "ouvert": bool(ops) and ops[-1].nom == "tenir" and ops[-1].ms is None}
        self.journal.append(entree)
        self.suivant = entree
        self.memoire.carte.essayer(sig)
        if self._inactif22() and self._est_sortie22(ops):
            self.issue_menu22 = (t, cle, cmd)
        if mode == "acteur":
            self.memoire.exemple(sig, ops)
        action.meta["phase22"] = f"{mode}: {cmd}"[:200]
        return action

    @staticmethod
    def _est_sortie22(ops):
        return any(o.touches or o.boutons or o.nom in {"clic", "clics", "glisser"} for o in ops)

    def _hors_journal22(self, choix, largeur, hauteur, t, cle):
        ops, cadre = choix or ([], None)
        if not ops:
            return Action("skip", {}, {"phase22": "depart"})
        action, _, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, cadre, self.sequence)
        self.dernier_outil = action.tool
        if self.visee_clic:
            self.cible_emise22 = action.tool != "skip" and any(o.nom in POINTEUR_TEST22-{"molette"} for o in ops)
        commande = ecrire21(ops)
        if self._est_sortie22(ops):
            self.issue_menu22 = (t, cle, commande)
        action.meta["phase22"] = f"depart: {commande}"[:200]
        return action

    def _clore(self, entree):
        """A program was replaced: if nothing but a timer changed while it ran, it did nothing on that screen."""
        if entree is not None and entree["cle"] is not None and entree["change"] is not None and entree["actif"] < FIGE21:
            self.memoire.inutile(entree["cle"], entree["cmd"])

    # ---- menus ----
    def _connu(self, ecran, refutes=False):
        """Index of the remembered menu screen this frame shows, or None."""
        meilleur, part = None, MEME_ECRAN21
        for i, connu in enumerate(self.ecrans):
            if connu["refute"] is refutes and ecran.montre(connu["ecran"]) >= part:
                meilleur, part = i, ecran.montre(connu["ecran"])
        return meilleur

    def _menus(self, t):
        """On a remembered menu screen: (program, its game area) to play, [] to let the last one take effect;
        None when the model plays."""
        ecran = self.ecran_vu
        if not self.ecrans and t <= OUVERTURE21 and ecran.lisible():
            self.ecrans.append({"ecran": ecran, "sortie": None, "refute": False, "genre": "menu", "ouverture": True})
        ici = self._connu(ecran)
        if self.en_game_over:
            meme = (self.ecran_over22 is None or ecran.montre(self.ecran_over22) >= MEME_ECRAN21)
            if ici is None and not meme:
                if self.depart_over22 and self.scene.bouge and .0008 <= self.scene.delta <= .12:
                    self._reprendre_jeu22()
                else:
                    self.depart_over22 = True
            else:
                self.depart_over22 = False
        if self.menu is not None and ici != self.menu:                  # the screen was left
            self.statistiques["sorties_depart21"] += 1
            quitte = self.ecrans[self.menu]
            if ici is None and self.etat_coach in ("menu", "over") and not self.en_game_over:
                self.etat_coach = ""
            if not self.modele_joue and self.dernier_choix:
                quitte["sortie"] = self.dernier_choix
            elif self.modele_joue:
                joues = [e for e in self.journal if e["mode"] == "acteur" and e["prog"] and e["t"] <= t-self.latence+.15]
                if joues:
                    quitte["sortie"] = (joues[-1]["prog"], joues[-1]["cadre"])
        if ici is not None and ici != self.menu:                        # a menu screen comes up
            self.menu_t, self.candidat_i, self.modele_joue, self.preuves, self.dernier_choix = t, 0, False, 0, None
            self.statistiques["menus22"] += 1
            if self.ecrans[ici]["genre"] == "over":
                self._entrer_over22(t, ecran)
            elif self.jeu_t is not None and t-max(self.jeu_t, self.mort_t) >= VIE22 and self.menu is None:
                self._fin_de_vie(t)
        self.menu = ici
        if ici is None:
            self.etat_semantique = "MENU" if self._inactif22() else "PLAYING"
            return None
        connu = self.ecrans[ici]
        # play seen on what code took for a menu: the avatar answering the keys, a counter going up
        if (not self.en_game_over
                and ((self.suivi.avatar is not None and self.suivi.avatar["t"] == t) or self.scene.compteur)):
            self.preuves += 1
            if self.preuves >= PREUVES22:
                self._refuter()
                return None
        scripts = connu["ouverture"] or connu["sortie"] is not None
        patience = PATIENCE21 if connu["ouverture"] else PATIENCE_SORTIE22
        if not self.modele_joue and (not scripts or t-self.menu_t >= patience):
            self.modele_joue = True               # not a menu these inputs leave: the model reads its buttons
        if self.modele_joue:
            self.etat_semantique = "MENU"
            return None
        self.etat_semantique = "MENU"
        self.statistiques["depart21"] += 1
        if self.pas % CANDIDAT21:
            return []
        ordre = ([connu["sortie"]] if connu["sortie"] else [])+[(lire21(c), None) for c in self.candidats]
        echecs = self.echecs_menu22.get(self.cle_vue, ())
        for _ in ordre:
            choix = ordre[self.candidat_i % len(ordre)]
            self.candidat_i += 1
            if ecrire21(choix[0]) not in echecs:
                self.dernier_choix = choix
                self.statistiques["sorties_rejouees22"] += choix is connu["sortie"]
                return choix
        self.modele_joue = True
        return None

    def _refuter(self):
        if self.menu is not None:
            self.ecrans[self.menu]["refute"] = True
            self.menu, self.modele_joue = None, True
            self.etat_coach = "playing"
            self.etat_semantique = "PLAYING"

    def _entrer_over22(self, t, ecran, cause="", *, signal="menu"):
        if self.en_game_over:
            return
        if self.jeu_t is not None:
            self._fin_de_vie(t, cause, signal=signal)
        self.jeu_t, self.en_game_over, self.ecran_over22 = None, True, ecran
        self.depart_over22 = False
        self.etat_coach = "over"

    def _reprendre_jeu22(self):
        self.en_game_over, self.ecran_over22, self.depart_over22 = False, None, False
        self.etat_coach = "playing"

    def _fin_de_vie(self, t, cause="", *, signal="menu"):
        if self.en_game_over:
            return
        if t-self.mort_t >= MORT_ECART22:
            self.statistiques["morts22"] += 1
            self.vie += 1
            self.mort_t = t
            self.causes_reprise[signal] = self.causes_reprise.get(signal, 0)+1
            actions = self.memoire.gagnants(ecrire21) or [
                e["cmd"] for e in self.journal if e["mode"] == "acteur" and e["actif"]]
            self.memoire.mort(t, actions)
            if self.redemarrages or not cause:
                self.autopsie = t
            if self.redemarrages:
                self.vues_autopsie = tuple(self.images)
                self.reprise = Reprise22()
                self.mouvement, self.suivi = Mouvement22(), Suivi22()
                self.memoire.carte.ici = None
                self.cle_vue, self.zone_vue = None, None
                self.en_cours, self.suivant, self.pointeur = None, None, None
                self.ecran_coach = None
                self.engage_debut = self.engage_fin = -1.
                self.jeu_t, self.etat_coach, self.fige = None, "", 0
                self.bouge_fenetre = False
                self.camera_recente.clear()
                self.temps_calmes22.clear()
                self.cible_vue22 = None
                self.cible_emise22 = False
                self.issue_menu22 = None
                self.journal.clear()
                courante = self.images[-1] if self.images and self.images[-1][0] == t else None
                self.images.clear()
                if courante is not None:
                    self.images.append(courante)
                self.sondage_t, self.sondages_vus = None, set()
            self.bloc_memoire = None
        if cause:
            self.memoire.cause(t, cause)

    # ---- scripted turns ----
    def _sonder(self, t):
        """During the first seconds of play, short holds of each key the brief names until it was seen enough."""
        if not self.sondage or self.jeu_t is None or self._inactif22():
            return ""
        if self.sondage_prudent:
            recentes = [e for e in self.journal if e["mode"] == "acteur" and e["ops"]
                        and e["change"] is not None and t-e["t"] <= 3.]
            deja_actif = (self.scene.bouge or len(self.camera_recente) == 2 and all(self.camera_recente)
                          or any(e["actif"] for e in recentes)
                          or self.memoire.score_hausse_t is not None and t-self.memoire.score_hausse_t < 3.)
            if (not self.sondes_touches or len(recentes) < 2 or deja_actif
                    or t-self.jeu_t > 8. or max(e["change"] for e in recentes) >= RUPTURE21):
                return ""
            if self.sondage_t is None:
                self.sondage_t = t
            if t-self.sondage_t >= SONDAGE_S22:
                return ""
        elif t-self.jeu_t > 4.:
            return ""
        restantes = [k for k in self.sondes_touches if self.suivi.effets.get(k, (0, 0, 0))[2] < VUES22
                     and (not self.sondage_prudent or k not in self.sondages_vus)]
        if not restantes:
            return ""
        self.sondages_vus.add(restantes[0])
        self.statistiques["sondages22"] += 1
        return f"hold {restantes[0]} {SONDAGE_MS22}"

    def _secours(self, t):
        """Optional last resort: nothing paid and no new screen for SECOURS_S22 seconds -> a few seconds of
        inputs not tried on this screen. Never while the score rises."""
        if not self.secours_code or self.jeu_t is None:
            return ""
        if self.secours_t is not None and t-self.secours_t < SECOURS_DUREE22:
            pass
        elif t-max(self.jeu_t, self.memoire.hausse_t or 0., self.memoire.carte.nouveau_t or 0.,
                   (self.secours_t or -SECOURS_S22)+SECOURS_DUREE22) >= SECOURS_S22:
            self.secours_t = t
        else:
            return ""
        essais = self.memoire.carte.ici["essais"] if self.memoire.carte.ici else {}
        balayage = [f"hold {d} 600" for d in self.directions if not any(d in s.split("+") for s in essais)]
        balayage += ["tap Space", "tap Enter"]+[f"click {x} {y}" for y in (170, 500, 830) for x in (170, 500, 830)]
        self.secours_i += 1
        self.statistiques["secours22"] += 1
        return balayage[(self.secours_i-1) % len(balayage)]

    # ---- the prompts ----
    def _vue(self, image, cote, marques=False, t=0., *, grille=None):
        """What the model sees: the game area, enlarged when small, the last moves, the grid on top."""
        boite = self.cadre.image
        zone = (boite[2]-boite[0],boite[3]-boite[1]) if boite else image.size
        cote_vue = max(zone)
        if cote_vue < PETIT21:
            k = min(3, -(-PETIT21//cote_vue))
            vue = image.resize((zone[0]*k,zone[1]*k),Image.NEAREST,box=boite)
            vue.thumbnail((cote,cote),Image.Resampling.BILINEAR)
        elif cote_vue > cote:
            taille = tuple(max(1,round(v*cote/cote_vue)) for v in zone)
            vue = image.resize(taille,Image.Resampling.BILINEAR,box=boite,reducing_gap=2.)
        else:
            vue = image.crop(boite) if boite else image
        if marques:
            vue = marquer22(vue, None, zone, self.suivi, self.scene, t)
        if grille is None:
            grille = self.avec_souris
        return quadriller22(vue, discret=True) if grille else vue

    def _demander(self, *arguments, **options):
        precis = getattr(self.client, "demander22", None)
        if precis is not None:
            return precis(*arguments, **options)
        return self.client.demander(*arguments, **options), False

    def _jeu_calme22(self, t):
        if (not self.reflexion_calme or self.jeu_t is None or self._inactif22() or self.scene.camera
                or len(self.temps_calmes22) < 3 or not all(self.temps_calmes22)
                or self.memoire.carte.defile(t)):
            return False
        # A still picture alone can be a nested menu. Require recent evidence from this scene.
        arrivee = max(self.jeu_t, self.coach_ecran_t22, self.menu_t, self.mort_t)
        score_t = self.memoire.score_hausse_t
        avatar = self.suivi.avatar
        return (self.preuve_jeu_t22 >= arrivee or score_t is not None and score_t >= arrivee
                or avatar is not None and avatar["t"] >= arrivee)

    def _observer_cible22(self, obs, retour, t, rupture):
        emise, self.cible_emise22 = self.cible_emise22, False
        point = (getattr(obs, "held", None) or {}).get("pointer")
        if rupture or retour.get("dropped") or not point:
            self.cible_vue22 = None
        elif (emise and retour.get("ok") is True and not retour.get("notice")
              or self.cible_vue22 and tuple(point) != self.cible_vue22[1]
              and getattr(obs, "program_left_s", 0.)):
            self.cible_vue22 = (t, tuple(point))

    def _cible22(self, info, image, t):
        if not self.visee_clic or not self.avec_souris or self.cible_vue22 is None:
            return None
        quand, (x, y) = self.cible_vue22
        if t-quand > 3. or quand <= self.rupture_t:
            return None
        x0,y0,x1,y1 = self.cadre.ecran or (0,0,info.get("width") or image.width,info.get("height") or image.height)
        if x0 <= x < x1 and y0 <= y < y1:
            return round((x-x0)*999/max(1,x1-x0-1)), round((y-y0)*999/max(1,y1-y0-1))
        return None

    def _acteur22(self, image, info, t, refus, cle, vif):
        etat = ("over" if self.en_game_over else self.ecrans[self.menu]["genre"]
                if self.menu is not None else self.etat_coach or "playing")
        if self.bloc_fixe is None:
            fixe = [self._brief(info)]
            if self.touches_brief:
                fixe.append("Keys this game names: "+" ".join(self.touches_brief))
            fixe.append("Images show the game area.")
            if self.marques:
                fixe.append(LEGENDE22)
            if self.avec_souris:
                fixe.append("Edge graduations mark pointer coordinates from 0 to 999.")
            self.bloc_fixe = "\n".join(fixe)
        if etat != self.etat_memoire:
            self.bloc_memoire = None
        if self.bloc_memoire is None:
            self.bloc_memoire = "PLAYBOOK / MEMORY:\n"+self.memoire.playbook(etat,self.plan,ecrire21)
            self.etat_memoire = etat
        contact = self.suivi.contact(t) if self.cadence_arcade or self.garde_latence_vues else None
        rapide = vif or contact is not None or (
            self.cadence_arcade and self.suivi.autonomes(t, self.preuve_jeu_t22 == t))
        anime = len(self.images) >= 2 and (vif or self.scene.camera or self.scene.bouge or self.scene.cases >= ANIME22)
        calme = self.fige >= 1 or self.menu is not None or etat != "playing"
        cote = COTE_VIF22 if anime and not calme else COTE21
        self.statistiques["vues_vives22"] += cote == COTE_VIF22
        vues = []
        mini, maxi = (.30,1.35) if self.fenetre_vues_large else (.45,.75)
        candidats = ((temps,jpeg) for temps,jpeg in reversed(self.images)
                     if mini <= t-temps <= maxi and temps >= max(self.rupture_t,self.mort_t))
        candidat = (min(candidats,key=lambda vue: abs(t-vue[0]-.55),default=None)
                    if self.fenetre_vues_large else next(candidats,None))
        cote_avant = 384
        if self.garde_latence_vues and (vif or contact is not None) and self.latences_acteur22:
            p50 = median(self.latences_acteur22)
            if p50 > 550.:
                cote_avant = 256
            if p50 > 900. and contact is not None and contact <= 1.2:
                candidat, cote = None, COTE_VIF22
        if self.deux_vues and anime and not calme and candidat:
            with Image.open(io.BytesIO(candidat[1])) as avant:
                if self.cadre.image is None and max(avant.size) > cote_avant:
                    echelle = cote_avant/max(avant.size)
                    avant.draft("RGB",tuple(max(1,round(v*echelle)) for v in avant.size))
                vues.append(self._vue(avant if avant.mode == "RGB" else avant.convert("RGB"),cote_avant,grille=False))
                vues[-1].load()
        cible = self._cible22(info,image,t)
        maintenant = self._vue(image,cote,self.marques,t)
        vues.append(viseur22(maintenant,cible) if cible else maintenant)
        self.statistiques["deux_vues22"] += len(vues)==2
        if self.fenetre_vues_large:
            self.dt_vues22.append(round(t-candidat[0],3) if len(vues)==2 else None)
        texte = ["Images: earlier, then NOW." if len(vues)==2 else "Image: NOW.", self._temps(info,t),
                 "Recent inputs (oldest first):\n"+self._journal_acteur22(4)]
        if cible:
            texte.append(f"Last pointer target (crosshair): {cible}")
        effets = self.suivi.controles()
        if effets:
            texte.append("Observed control effects (hints): "+effets)
        exploration = self.memoire.carte.exploration(t,self.directions)
        if exploration:
            texte.append("EXPLORATION: "+exploration[:130])
        vains = self.memoire.echecs_locaux(cle, ecrire21)
        if vains:
            texte.append("no effect on this screen: "+" | ".join(vains))
        if self.memoire_incrementale and self.memoire.experience:
            e = self.memoire.experience
            if t-e["t"] <= 10.:
                texte.append("TEST: "+e["texte"])
        alertes = self._alertes(refus,cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        reflexion = self._jeu_calme22(t)
        if reflexion:
            texte.append("Use exactly two lines. THINK: one short sentence about the goal, obstacles and next moves. "
                         "CMD: a valid chain of 2 to 5 commands.")
        else:
            if self.reflexion_calme:
                texte.append("Reply with ONE line of commands and nothing else.")
            if self.cadence_arcade and rapide and not self._inactif22():
                texte.append("FAST ACTION: output ONE short decisive move (150-400 ms), do NOT chain opposite directions.")
        texte.append("Your commands:")
        blocs = (self.bloc_fixe,self.bloc_memoire,"\n".join(texte))
        texte = blocs if self.prefixe and isinstance(self.client,Client22) else "\n".join(blocs)
        temperature = .35 if self.fige >= 2 or self._boucle() else 0.
        if self.degel_boucle:
            repetitions = self._repetitions22(cle)
            derniere = next((e["prog"] for e in reversed(self.journal) if e["cle"] == cle and e["ops"]), [])
            if repetitions >= 2 or self._commande_vaincue22(cle, derniere):
                temperature = .55 if repetitions >= 4 else .35
                self.statistiques["degel_boucle22"] += 1
        debut = perf_counter()
        try:
            self.appels_calmes22 += reflexion
            reponse, coupe = self._demander(ACTEUR_PLUS22 if self.reflexion_calme else ACTEUR22, vues, texte,
                                            160 if reflexion else ACTEUR_JETONS22,
                                            ligne="plan" if reflexion else True, temperature=temperature)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            self.pannes += 1
            if self.pannes >= PANNES22:           # the server is down or stuck: stop paying for it at every step
                self.pause_modele = t+min(PAUSE_MAX22, 2.**(self.pannes-PANNES22+1))
                self.statistiques["disjoncteur22"] += 1
            return None
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.pannes = 0
        self.statistiques["reponses"] += 1
        self.latences_acteur22.append(self.latences_inference_ms[-1])
        self.statistiques["reponse_vide"] += not reponse.strip()
        self.statistiques["coupes22"] += coupe
        return extraire_commande22(reponse, coupe, reflexion=reflexion)

    def _journal_acteur22(self, n):
        if not self.feedback_causal:
            return self._journal(n)
        lignes = []
        for entree in list(self.journal)[-n:]:
            delta = entree["change"]
            if delta is None:
                effet = "NOT OBSERVED YET"
            elif delta < .002:
                effet = "NO VISUAL EFFECT"
            elif delta < .01:
                effet = f"TINY CHANGE ({delta:.1%})"
            elif delta < .15:
                effet = f"MOVED / CHANGED ({delta:.1%})"
            else:
                effet = "NEW SCREEN / BIG SHIFT"
            score = entree.get("score_delta", 0.)
            effet += " + SCORE UP" if score > 0 else " - SCORE DROP" if score < 0 else ""
            lignes.append(f"  t={entree['t']:.0f}s: {entree['cmd'][:90]} -> {effet}")
        return "\n".join(lignes) if lignes else "  (none yet)"

    def _raison_coach22(self, t, delta, cle):
        if self.autopsie is not None:
            return "autopsie"
        if (cle and cle not in self.coach_menu22 and self.ecran_vu is not None and self.ecran_vu.lisible()
                and self._connu(self.ecran_vu) is None and 0.6 <= t-self.rupture_t <= 3.
                and self.fige >= 3 and delta < .004 and not self.scene.bouge):
            return "menu"
        debut_stagnation = max(self.jeu_t or 0., self.mort_t, self.coach_ecran_t22,
                               self.memoire.score_hausse_t or 0.)
        if t-debut_stagnation >= 20. and self.coach_stagnation22 != debut_stagnation:
            return "stagnation"
        if t < 35.:
            etapes = (12.,28.)
            pret = self.coach_demarrages22 < len(etapes) and t >= etapes[self.coach_demarrages22]
            espace = self.coach_t is None or t-self.coach_t >= COACH_MIN21
            return "routine" if pret and espace else ""
        carte = self.memoire.carte
        progres_t = max(self.memoire.score_hausse_t or -120., carte.nouveau_t or -120.)
        stable = t-max(0., self.mort_t)
        progression = t-progres_t <= 60. and stable >= 20.
        intervalle = (60. if stable >= 120. else 45.) if progression else COACH_ECART21
        return "routine" if self.coach_t is None or t-self.coach_t >= intervalle else ""

    def _conseiller22(self, info, t, delta, refus, cle, *, recevoir=True):
        boite = self.coach.recevoir() if recevoir else None
        if boite is not None:
            self.latences_coach_ms.append(boite["ms"])
            if boite["erreur"]:
                self.statistiques["coach_erreurs"] += 1
                self.erreurs_vlm = (self.erreurs_vlm+["coach "+boite["erreur"]])[-12:]
            elif (boite["partie"] != self.partie or t-boite["t"] > COACH_PERIME21
                  or boite.get("vie") not in (None,self.vie)):
                self.statistiques["conseils_perimes"] += 1
            else:
                self.statistiques["coach_reponses"] += 1
                self._noter22(boite["texte"], t, boite["t"], cle, autopsie=boite.get("autopsie",False))
        depuis = None if self.coach_t is None else t-self.coach_t
        if not self.images:
            return
        if self.coach_adaptatif:
            raison = self._raison_coach22(t, delta, cle)
            if not raison:
                return
        else:
            if not (depuis is None or depuis >= COACH_ECART21 or self.autopsie is not None
                    or (depuis >= COACH_MIN21 and (self.fige >= 3 or delta > RUPTURE21 or self._boucle()))):
                return
            raison = "autopsie" if self.autopsie is not None else "standard"
        if not self.coach.libre(self.partie):
            return
        fin, self.autopsie = self.autopsie, None
        leger = self.coach_adaptatif and raison in ("routine","menu")
        grand = raison == "menu" or self.menu is not None or self.etat_coach in ("menu","over")
        vues = self._vues_coach22(t, fin, leger=leger, grand=grand)
        self.vues_autopsie = ()
        texte = [self._brief(info), self._temps(info, t)]
        resume = self.memoire.resume(t, ecrire21)
        if resume:
            texte.append("What this game taught so far:\n"+resume)
        if self.plan:
            texte.append("Your previous plan: "+self.plan)
        if self.suivi.controles():
            texte.append("Keys seen to act: "+self.suivi.controles())
        texte.append("Recent inputs (oldest first):\n"+self._journal(8))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        ages = ", ".join(f"{t-quand:.1f} s ago" for quand, _ in vues[:-1])
        texte.append(f"Screenshots: {ages+', ' if ages else ''}and NOW (last).")
        if fin is not None:
            texte.append("A life or the game just ended: the older screenshots are its last moments. Say in DIED "
                         "what ended it and in PLAN how to avoid it.")
        if self.memoire_incrementale:
            texte.append(self.memoire.playbook(
                self.etat_coach or "playing", self.plan, ecrire21, t=t,
                exploration=self.memoire.carte.exploration(t,self.directions)))
            texte.append("TEST allowed." if self.memoire.autorise_test(t) else "TEST: none.")
            refuses = [test for etat,test in self.memoire.tests.values() if etat=="REFUTED"]
            if refuses:
                texte.append("REFUTED tests: "+" | ".join(refuses[-4:])[:460])
        if raison == "stagnation":
            texte.append("Diagnose why the score and scene have both stalled for at least 20 seconds.")
            self.coach_stagnation22 = max(self.jeu_t or 0., self.mort_t, self.coach_ecran_t22,
                                          self.memoire.score_hausse_t or 0.)
        if raison == "menu":
            self.coach_menu22.add(cle)
        if raison == "routine" and t < 35.:
            self.coach_demarrages22 = 2 if t >= 28. else 1
        self.coach.lancer(self.partie, t, COACH_INCREMENTAL22 if self.memoire_incrementale else COACH22,
                          [vue for _, vue in vues], "\n".join(texte), vie=self.vie,autopsie=fin is not None,
                          jetons=170 if leger else COACH_JETONS22)
        self.raisons_coach22[raison] = self.raisons_coach22.get(raison,0)+1
        self.coach_t, self.ecran_coach = t, (self.ecran_vu, cle)

    def _vues_coach22(self, t, fin=None, *, leger=False, grand=False):
        """Two older frames, small, and the frame of now at full size, all cut to the current game area. After a
        life ended the older ones are its last moments."""
        images = list(self.images)
        histoire = list(self.vues_autopsie) if fin is not None and self.vues_autopsie else images[:-1]
        ages = (8., 3.) if fin is None else (t-fin+1.6, t-fin+.8, t-fin+.2)
        choisies = [min(histoire, key=lambda x: abs(t-x[0]-4.))] if leger and histoire else []
        if leger:
            ages = ()
        for age in ages:
            avant = [i for i in histoire if i[0] <= t-age+(.6 if fin is None else .12)
                     and (fin is None or i[0] < fin)]
            if avant and all(avant[-1][0] != c[0] for c in choisies):
                choisies.append(avant[-1])

        def ouvrir(jpeg):
            return Image.open(io.BytesIO(jpeg)).convert("RGB")

        ancien_cote = 512 if leger or self.images_a20 and fin is not None else COTE_COACH22
        cote = COTE_VIF22 if leger and not grand else COTE21
        return ([(quand,self._vue(ouvrir(jpeg),ancien_cote)) for quand,jpeg in choisies]
                + [(images[-1][0],self._vue(ouvrir(images[-1][1]),cote))])

    def _noter22(self, texte, t, quand, cle, *, autopsie=False):
        champs, rejets = champs_coach22(texte)
        self.statistiques["died_rejetes22"] += rejets
        if champs.get("PLAN"):
            self.plan = champs["PLAN"][:190]
        self.memoire.apprendre(champs.get("MECHANIC") or champs.get("LEARNED",""),
                                limite=5 if self.memoire_incrementale else 3)
        notes = [f"{nom}: {champs[nom][:190]}" for nom in ("SCREEN", "LEARNED", "PLAN") if champs.get(nom)]
        if notes:
            self.notes = "\n".join(notes)
            self.statistiques["coach_appliques"] += 1
        score = champs.get("SCORE", "")
        valeur = nombre22(score)
        precedent = self.memoire.record_score()
        if valeur is not None:
            if self.redemarrages and not autopsie and self.memoire.chute_score(score) and self.jeu_t is not None:
                self._fin_de_vie(t, signal="score_drop")
            depuis = self.memoire.lectures[-1][0] if self.memoire.lectures else -1.
            signatures = [e["sig"] for e in self.journal
                          if depuis < e["t"] <= quand and e["sig"] and e["mode"]=="acteur"]
            self.lectures.append((quand,score[:24]))
            self.memoire.lecture(quand,score,signatures)
        strategie = champs.get("BEST_STRAT","")
        if (self.memoire_incrementale and valeur is not None and valeur > precedent and valeur > 0
                and strategie.casefold() not in ("","none","?","n/a")):
            self.memoire.meilleure_strategie = strategie[:120]
        if self.memoire_incrementale and not autopsie:
            test = champs.get("TEST","")
            commande, separateur, prediction = test.partition("=>")
            if separateur and prediction.strip():
                ops = normaliser_test22(commande)
                propos = ecrire21(ops)
                touches = {k for op in ops for k in op.touches}
                autorisees = TOUCHES_TEST22.union(self.touches_brief)
                risquees = INTERDITES_TEST22.union(k.casefold() for k in self.risques22)
                if (ops and all(op.nom != "ecrire" for op in ops) and touches <= autorisees
                        and not {k.casefold() for k in touches} & risquees):
                    if self.avec_souris or all(op.nom not in POINTEUR_TEST22 and not op.boutons for op in ops):
                        self.memoire.proposer(test,t,propos)
        self.bloc_memoire = None
        etat = champs.get("STATE", "").lower()
        etat_courant = self.ecran_coach is None or (
            self.ecran_coach[1] == cle and self.ecran_vu is not None
            and self.ecran_vu.montre(self.ecran_coach[0]) >= MEME_ECRAN21)
        coach_hors_over = (
            self.ecran_coach is None
            or self.ecran_over22 is None
            or self.ecran_coach[0].montre(self.ecran_over22) < MEME_ECRAN21
        )
        if (not autopsie and self.en_game_over and self.depart_over22 and self.menu is None
                and (etat_courant or coach_hors_over) and etat == "playing"):
            self._reprendre_jeu22()
        if (not autopsie and not self.en_game_over
                and (etat_courant or self.menu is None and etat == "playing")):
            self.etat_coach = next((nom for nom in ("playing", "menu", "over") if etat.startswith(nom)),
                                   self.etat_coach)
        if (not autopsie and not self.en_game_over and etat.startswith("playing") and self.menu is not None
                and (self.ecrans[self.menu]["sortie"] is None or self.candidat_i > 0)
                and self.ecran_coach is not None and self._connu(self.ecran_coach[0]) == self.menu
                and self.ecran_vu.montre(self.ecran_coach[0]) >= MEME_ECRAN21):
            self._refuter()                       # the coach saw play on what code took for a menu
        elif not autopsie and etat.startswith(("menu", "over")) and self.ecran_coach is not None:
            ecran, alors = self.ecran_coach
            if alors == cle and ecran.lisible() and self._connu(ecran) is None and self._connu(ecran, True) is None \
                    and len(self.ecrans) < ECRANS22 and self.scene.delta <= RUPTURE21:
                self.ecrans.append({"ecran": ecran, "sortie": None, "refute": False, "ouverture": False,
                                    "genre": "over" if etat.startswith("over") else "menu"})
        cause = champs.get("DIED", "")
        if not autopsie and etat.startswith("over") and etat_courant:
            self._entrer_over22(t, self.ecran_vu, cause, signal="coach_over")
        elif autopsie and cause:
            self.memoire.cause(t,cause)

    def bilan22(self, t=None):
        t = self.dernier_t if t is None else t
        return {**self.bilan21(), "controles": self.suivi.controles(), "ecrans": len(self.memoire.carte.noeuds),
                "menus": [(e["genre"], e["refute"], bool(e["sortie"])) for e in self.ecrans],
                "tendance": self.memoire.tendance(t), "morts": dict(self.memoire.morts),
                "gains": dict(self.memoire.gains.most_common(4)),
                "compteurs": dict(self.memoire.compteurs.most_common(4)), "plan": self.plan,
                "vies": 1+self.vie,"reprises":dict(self.causes_reprise),
                "best_life":self.memoire.meilleure_vie,"experiences":dict(self.memoire.tests),
                "appels_calmes22":self.appels_calmes22,"ruptures_plan22":self.rupture_plan22,
                "raisons_coach22":dict(self.raisons_coach22),"dt_deux_vues22":list(self.dt_vues22),
                **{k:self.statistiques[k] for k in ("reponse_vide","died_rejetes22","degel_boucle22")}}
