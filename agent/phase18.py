"""Phase 18 single-actor agent: bounded synchronous planning, adaptive vision, concurrent coach, causal memory."""
from __future__ import annotations

import base64
import json
import math
import re
from collections import deque
from concurrent.futures import Future, InvalidStateError
from concurrent.futures import TimeoutError as Depassement
from statistics import median
from time import perf_counter
from urllib.request import Request

from agent.phase10 import compact_brief10
from agent.phase11 import _curseur11
from agent.phase12 import ERREURS12, fraction_mouvement12
from agent.phase13b import DELTA13B, GAME_OVER13B, compiler13b, intention13b, schema13b
from agent.phase13c import preparer_plan13c
from agent.phase14 import AgentSSE14, evenements_sse14, plan_partiel14
from agent.phase14b import REPRISE14B, boutons14b
from agent.protocole import Action, grille_vers_pixels
from agent.vision18 import (CALME18, Regime18, bandes18, decoder18, encoder18, fine18, masque18, meme_endroit18,
                            miniature18, rendre18)


ATTENTE18 = .45
FIN18 = .051
AGE_MAX18 = 1.
RUPTURE18 = .18
TRANSITION18 = .12
HORIZON_RAPIDE18 = 400
HORIZON_NORMAL18 = 600
CLIC18 = 250
TAP18 = 100
PAUSE18 = 50
SEE18 = 48
COACH18 = 12.
COACH_ALERTE18 = 4.
RAYON18 = 40
BLOCAGE18 = 10.
FIGE18 = 2.
ETATS18 = ("MENU", "PLAYING", "GAME_OVER", "SHOP")
CHAMPS18 = ("MECHANICS", "STRATEGY", "AVOID", "VERIFIED_CONTROLS")
DERNIER18 = .45
STAGNANT18 = .03
SCORE18 = re.compile(r"[^.!?\n]*\b(?:score|scoring|points?)\b[^.!?\n]*[.!?]?", re.I)
MENU18 = re.compile(r"\b(?:main menu|title screen|start screen|press start|menu|credits|settings|options|paused?)\b", re.I)
FAIBLE18 = .6
CONFIRMATION18 = 1.
REJEUX18 = 3
ACTEUR18 = (
    'Play toward the public goal. Read NOW and return one line of compact JSON with the plan first: '
    '{"plan":["KEY"],"see":"avatar near left edge"}. see names location, target or danger in 3-7 words, '
    'at most 48 characters; write GAME OVER or MENU when the screen shows one. '
    'Default to ONE intent ["KEY"], ["KEY+hX,Y"] or ["continue"] to keep moving or aiming smoothly. '
    'Combine movement and pointer in one string with +, e.g. ["d+h750,500"]. '
    'Use 2-4 intents only for discrete grid taps or distinct UI clicks; on a grid or turn-based screen '
    'one intent is one step. Never oscillate opposite directions in one plan. '
    'JOURNAL lists recent inputs with their measured effect: do not repeat an input marked blocked, '
    'and on LOOP_ALERT choose a direction or target outside the loop. '
    'Never click a region listed in AVOID_NOW. MENU_CANDIDATES are optional button hints: choose visually. '
    'On a menu or game-over screen act on the visible start or retry control, or press the key the brief names. '
    'Use wait only when releasing input helps. '
    'SCORE_RULE says what the score counts: choose the plan that raises it and never endanger what it says '
    'must survive or be kept. When it counts survival time, do not move what must survive toward threats.'
)
COACH_SYSTEME18 = (
    "You coach a player of an unfamiliar browser game. The first images are chronological captures, the last "
    "capture is NOW; the final image shows the top and bottom HUD bands of NOW at full resolution. Use the public "
    "brief, your previous notes and the input journal. Keep previous mechanics that still hold and never guess. "
    "STRATEGY must maximise SCORE_RULE: when the score counts survival or time, protect what must survive and "
    "keep it away from threats; when it counts things gathered or destroyed, go for them. "
    "Never advise moving or exposing what must survive unless it is being hit where it stands. "
    "Reply with exactly these five lines, short phrases:\n"
    "STATE: MENU|PLAYING|GAME_OVER|SHOP\nMECHANICS: what the inputs do\n"
    "STRATEGY: one practical tactic for the next seconds\nAVOID: what failed or cost progress\n"
    "VERIFIED_CONTROLS: inputs confirmed by a visible effect"
)


def regle_score18(description):
    """The sentences of the public brief that say what the score counts."""
    phrases = [compact_brief10(m[0], 220) for m in SCORE18.finditer(str(description))]
    return compact_brief10(" ".join(dict.fromkeys(p for p in phrases if p)), 280)


def schema18(cap, ops):
    """Plan-first reply with the longer see field."""
    schema = schema13b(cap, ops, voir_max=SEE18)
    objet = schema["json_schema"]["schema"]
    objet["properties"] = {nom: objet["properties"][nom] for nom in ("plan", "see")}
    objet["required"] = ["plan", "see"]
    return schema


def lire18(texte, fin):
    if fin == "length":
        return "", []
    try:
        objet = json.loads(texte)
    except (TypeError, ValueError):
        return "", []
    if not isinstance(objet, dict) or set(objet) != {"see", "plan"}:
        return "", []
    voir, plan = objet["see"], objet["plan"]
    if (not isinstance(voir, str) or len(voir) > SEE18 or not isinstance(plan, list) or not 1 <= len(plan) <= 4
            or not all(isinstance(p, str) for p in plan)):
        return "", []
    return voir, plan


def lire_coach18(texte, ancien):
    """Merge a coach reply into the previous notes. An unknown STATE rejects the whole reply."""
    lu = {}
    for ligne in str(texte).splitlines()[:10]:
        nom, delim, valeur = ligne.partition(":")
        nom = nom.strip().upper().replace(" ", "_")
        valeur = compact_brief10(valeur, 110)
        if delim and nom in ("STATE", *CHAMPS18) and valeur and nom not in lu:
            lu[nom] = valeur
    etat = lu.get("STATE", "").upper().replace(" ", "_")
    if etat not in ETATS18:
        return None
    notes = {"STATE": etat}
    for nom in CHAMPS18:
        valeur = lu.get(nom, "")
        notes[nom] = ancien.get(nom, "") if valeur.casefold() in {"", "none", "unknown", "unchanged", "same", "?"} else valeur
    return notes


def compiler18(plan, cap, ops, largeur, hauteur, held=(), *, horizon, tap=False):
    """One intent gets the adaptive horizon. A held key stays down until the next reply replaces it."""
    if plan == ["wait"]:
        return cap.verifier(Action("wait", {"duration_ms": horizon, "release_inputs": True}, {"phase": "wait18"}),
                            largeur, hauteur)
    if len(plan) != 1 or plan == ["continue"] or "sequence" not in cap.outils:
        return compiler13b(plan, cap, ops, largeur, hauteur, held, tenir_final=True)
    intention = intention13b(plan[0], cap.cles.values(), ops)
    if intention is None:
        return None
    cles, pointeur = intention
    pas = []

    def ajouter(touches, boutons, ms, position=None):
        pas.append({"keys": list(touches), "buttons": boutons, "duration_ms": ms,
                    **({"x": position[0], "y": position[1]} if position is not None else {})})

    if pointeur is None:
        if tap:
            if set(held).intersection(cles):
                ajouter([], [], PAUSE18)
            ajouter(cles, [], TAP18)
            ajouter([], [], PAUSE18)
        else:
            ajouter(cles, [], horizon)
    else:
        op, positions = pointeur
        cible = positions[0]
        if op == "d":
            ajouter(cles, [], 50, cible)
            ajouter(cles, ["left"], 80, cible)
            ajouter(cles, ["left"], 120, positions[1])
            ajouter(cles, [], max(50, horizon-250), positions[1])
        elif op in {"c", "r"}:
            ajouter(cles, [], 50, cible)
            ajouter(cles, ["right" if op == "r" else "left"], 80, cible)
            ajouter(cles, [], max(50, horizon-130), cible)
        else:
            ajouter(cles, ["left"] if op == "h" else [], horizon, cible)
    return cap.verifier(Action("sequence", grille_vers_pixels({"steps": pas}, largeur, hauteur), {"phase": "vlm18"}),
                        largeur, hauteur)


class Veto18:
    """A click zone is blocked only after two consecutive clicks there left the screen unchanged."""

    def __init__(self):
        self.echec = None
        self.blocs = deque(maxlen=12)

    @staticmethod
    def proche(a, b):
        return (a[0]-b[0])**2+(a[1]-b[1])**2 <= RAYON18**2

    def observer(self, point, effet, t):
        if effet >= DELTA13B:
            self.echec = None
            return False
        double = self.echec is not None and self.proche(self.echec, point)
        self.echec = None if double else point
        if double:
            self.blocs.append((t, point))
        return double

    def refuse(self, point, t):
        return any(t-instant <= BLOCAGE18 and self.proche(p, point) for instant, p in self.blocs)

    def secteurs(self, t):
        return list(dict.fromkeys(p for instant, p in self.blocs if t-instant <= BLOCAGE18))


class Journal18:
    """The last six inputs with their measured effect, and the A-B-A-B loop test."""

    def __init__(self):
        self.entrees = deque(maxlen=6)

    def noter(self, plan, effet, stagnant=False, reference=None):
        self.entrees.append((" > ".join(plan), effet, stagnant, reference))

    @staticmethod
    def echec(entree):
        return entree[1] < DELTA13B or entree[2]

    def texte(self):
        def verdict(entree):
            if entree[2] and entree[3]:
                return f"blocked (only {100*entree[1]:.1f}%, a full step changes about {100*entree[3]:.1f}%)"
            if entree[2]:
                return f"blocked (only the same {100*entree[1]:.1f}% change as before)"
            return f"{'moved' if entree[1] >= DELTA13B else 'blocked'} ({100*entree[1]:.1f}%)"

        return " | ".join(f"{entree[0]} -> {verdict(entree)}" for entree in self.entrees)

    def boucle(self):
        actions = [entree[0] for entree in self.entrees][-4:]
        if len(actions) == 4 and actions[0] == actions[2] and actions[1] == actions[3] and actions[0] != actions[1]:
            return actions[0], actions[1]
        return None

    def bloquees(self, touches, ops):
        """Keys of a single-key input that failed on its last two uses."""
        if len(self.entrees) < 2:
            return ()
        a, b = list(self.entrees)[-2:]
        if a[0] != b[0] or not self.echec(a) or not self.echec(b):
            return ()
        intention = intention13b(b[0], touches, ops)
        return tuple(intention[0]) if intention and intention[1] is None else ()


class Discret18:
    """Turn-based evidence: a held key changes the scene once, then nothing moves while it stays down."""

    def __init__(self):
        self.preuves = deque(maxlen=3)
        self.actif = False
        self.spontane = 0

    def maintien(self, debut, suite):
        if debut < DELTA13B and suite < DELTA13B:
            return
        self.preuves.append(suite < DELTA13B)
        self.actif = len(self.preuves) == 3 and all(self.preuves)

    def repos(self, delta):
        """A tick without any input: motion there means the game runs by itself."""
        self.spontane = self.spontane+1 if delta >= CALME18 else 0
        if self.spontane >= 3:
            self.actif = False
            self.preuves.clear()


class AgentPhase18(AgentSSE14):
    prompt_acteur13b = ACTEUR18
    construire_schema13b = staticmethod(schema18)
    attente_sync18 = ATTENTE18
    horloge18 = staticmethod(perf_counter)

    def etat13b(self):
        super().etat13b()
        self.sse14 = deque(maxlen=2048)
        self.cadre18 = None
        self.cadre_precedent18 = None
        self.fin18 = None
        self.masques18 = {}
        self.historique18 = deque(maxlen=60)
        self.restant18 = None
        self.regime18 = None
        self.attente18 = None
        self.programme18 = None
        self.ancien18 = None
        self.emis18 = False
        self.dernier18 = None
        self.journal18 = Journal18()
        self.veto18 = Veto18()
        self.discret18 = Discret18()
        self.notes18 = {}
        self.etat_coach18 = None
        self.verrou18 = False
        self.verifies18 = {}
        self.start_macro18 = None
        self.transition18 = None
        self.rejeux18 = 0
        self.pas18 = deque(maxlen=12)
        self.faibles18 = 0
        self.derniere_activite18 = 0.
        self.derniere_demande18 = -9.
        self.rupture18 = None
        self.see_fin18 = -9.
        self.see_menu18 = -9.
        self.lus18 = 0
        self.sans_effet18 = 0
        self.vetoes18 = None
        self.dernier_deblocage18 = -9.
        self.deblocages18 = 0
        self.repos_depuis18 = 0.
        self.candidats18 = ()
        self.vue_candidats18 = None
        self.prochain_coach = 6.
        self.dernier_coach = -20.

    def reinitialiser_partie(self, obs):
        super().reinitialiser_partie(obs)
        self.statistiques["parties18"] += 1

    # ------------------------------------------------------------------ observation

    def _observer18(self, obs, t):
        self.cadre_precedent18, self.cadre18 = self.cadre18, decoder18(obs.image)
        avant, vue = self.precedent_visuel, miniature18(self.cadre18)
        self.fin18 = fine18(self.cadre18)
        delta = fraction_mouvement12(avant, vue) if avant is not None and vue is not None else 0.
        if vue is not None:
            self.precedent_visuel = vue
        self.mouvements.append(delta)
        if delta >= CALME18:
            self.derniere_activite18 = t
        if delta >= DELTA13B:
            self.dernier_changement13b = t
        self.immo = self.immo+1 if delta < CALME18 else 0
        if delta > RUPTURE18:
            self.rupture18 = t
            self.statistiques["ruptures18"] += 1
        if delta > TRANSITION18:
            self.veto18.blocs.clear()
        if obs.image and t >= self.suivante_capture13b:
            self.memoire13b.append((t, obs.image))
            self.suivante_capture13b = t+.45
        held = obs.held or {}
        if held.get("keys") or held.get("buttons") or float(obs.program_left_s) > 0:
            self.repos_depuis18 = t
        elif t-self.repos_depuis18 >= .39:
            self.discret18.repos(delta)
        while self.lus18 < len(self.sse14):
            mesure = self.sse14[self.lus18]
            self.lus18 += 1
            see = mesure.get("see") or ""
            # A see field is dated by the frame it describes, not by the tick that reads it.
            if GAME_OVER13B.search(see) or REPRISE14B.search(see):
                self.see_fin18 = mesure.get("t_s", t)
            elif MENU18.search(see):
                self.see_menu18 = mesure.get("t_s", t)
        return delta, vue

    def _fixe18(self, t):
        """Static for two seconds, or never seen moving since the game opened."""
        return t-self.derniere_activite18 >= FIGE18 or self.derniere_activite18 <= 0.

    def _lisible18(self, t):
        return (self.etat_semantique in {"MENU", "GAME_OVER", "SHOP"} or self.discret18.actif or self._fixe18(t))

    def _etat18(self, t):
        """Local game-over and menu evidence. A coach verdict of MENU or GAME_OVER is never downgraded here."""
        fixe = t-self.derniere_activite18
        signe = max(self.see_fin18, self.see_menu18)
        if (not self.verrou18 and self.etat_semantique in {"MENU", "GAME_OVER"} and fixe < .45
                and self.regime18.lisse >= 2*CALME18 and t-signe > 3.):
            # A locally inferred screen state ends once the scene has clearly been moving again.
            self.etat_semantique = "PLAYING"
            return
        if self.etat_semantique == "GAME_OVER":
            return
        vu = t-self.see_fin18 <= 4.
        brusque = self.rupture18 is not None and self.derniere_activite18 <= self.rupture18+.45 and fixe >= 1.5
        if (vu and fixe >= 1.) or (brusque and (vu or (fixe >= 3. and self.sans_effet18 >= 2))):
            self.etat_semantique = "GAME_OVER"
            self.statistiques["game_over_local18"] += 1
        elif not self.verrou18 and self.etat_semantique == "UNKNOWN" and t-self.see_menu18 <= 2. and fixe >= 1.:
            self.etat_semantique = "MENU"

    # ------------------------------------------------------------------ effect of the last program

    def _clore18(self, programme, delta, t):
        if (programme and programme["genre"] == "maintien" and programme["clavier"] and programme["effet_t"] is not None
                and not programme["clos"] and t-programme["effet_t"] >= .35):
            programme["clos"] = True
            self.discret18.maintien(programme["debut"], max(programme["suite"], delta))

    def _suivre18(self, obs, t, delta, vue):
        if self.transition18 is not None:
            plan, instant, avant, mobile = self.transition18
            mobile = mobile or delta >= CALME18
            self.transition18 = (plan, instant, avant, mobile)
            if t-instant >= CONFIRMATION18-.001:
                # The input starts play when the screen it opened is still there one second later
                # and the actor, looking at that screen, did not describe another menu.
                tenu = mobile or (vue is not None and fraction_mouvement12(avant, vue) > TRANSITION18)
                menu = max(self.see_menu18, self.see_fin18) >= instant-.001
                self.transition18 = None
                if tenu and not menu:
                    self.start_macro18, self.rejeux18 = plan, 0
                    self.statistiques["start_macro18"] += 1
                    self.verrou18 = False
                    if self.etat_semantique in {"MENU", "GAME_OVER", "UNKNOWN"}:
                        self.etat_semantique = "PLAYING"
        p = self.programme18
        if p is None:
            return
        if p["effet_t"] is None:
            ancien = self.ancien18
            if ancien is not None and ancien["effet_t"] is not None:
                # The program still playing keeps being measured while its successor waits for its grid point.
                cle = "debut" if t-ancien["effet_t"] <= .25 else "suite"
                ancien[cle] = max(ancien[cle], delta)
            if not self.emis18:
                return
            self.emis18 = False
            ok = (obs.last_action or {}).get("ok")
            self.statistiques["macros_accusees"] += ok is True
            self.statistiques["refus"] += ok is False
            ancien, self.ancien18 = self.ancien18, None
            if ancien is not None and ancien["effet_t"] is not None and not ancien["juge"] and vue is not None:
                # A hold replaced before its verdict is judged here, on the last frame it produced.
                ancien["juge"] = True
                self._juger18(ancien, fraction_mouvement12(ancien["avant"], vue), t)
            self._clore18(ancien, delta, t)
            if ok is not True:
                self.programme18 = None
                return
            p["effet_t"], p["avant"], p["avant_fin"] = t, vue, self.fin18
            if p["mesure"]:
                self.ages_application_sdk_ms.append(1000*(t-p["origine_t"]))
            return
        age = t-p["effet_t"]
        if age <= .25:
            p["debut"] = max(p["debut"], delta)
        elif age <= p["duree"]+.05:
            p["suite"] = max(p["suite"], delta)
        if not p["juge"] and age >= .19 and vue is not None:
            effet = fraction_mouvement12(p["avant"], vue)
            if effet >= DELTA13B or age >= .39:
                p["juge"] = True
                self._juger18(p, effet, t)
        if age >= p["duree"]-.01:
            self._clore18(p, 0., t)

    def _juger18(self, p, effet, t):
        stagnant = False
        if p["clavier"] and len(p["plan"]) == 1 and DELTA13B <= effet < STAGNANT18:
            # A key that only repeats the same small change (a counter, a message) did not move anything.
            masque = masque18(p.get("avant_fin"), self.fin18)
            stagnant = meme_endroit18(self.masques18.get(p["plan"]), masque)
            self.masques18[p["plan"]] = masque
            self.statistiques["stagnations18"] += stagnant
        reference = None
        if p["genre"] == "tap" and p["clavier"] and len(p["plan"]) == 1 and effet < TRANSITION18:
            # In turn-based play a step much smaller than the usual one only moved counters or other actors.
            normal = max(self.pas18, default=0.)
            if normal >= 2*DELTA13B and DELTA13B <= effet < FAIBLE18*normal:
                stagnant, reference = True, normal
                self.statistiques["pas_faibles18"] += 1
                self.faibles18 += 1
                if self.faibles18 >= self.pas18.maxlen:
                    # Twelve weak steps in a row: the scale of a step changed, the reference starts again.
                    self.pas18.clear()
                    self.faibles18 = 0
            else:
                self.pas18.append(effet)
                self.faibles18 = 0
        self.dernier18 = (p["plan"], effet, stagnant)
        self.journal18.noter(p["plan"], effet, stagnant, reference)
        self.sans_effet18 = 0 if effet >= DELTA13B and not stagnant else self.sans_effet18+1
        if len(p["plan"]) == 1 and p["clavier"]:
            self.verifies18.setdefault(p["plan"][0], deque(maxlen=8)).append(effet)
        if p["point"] is not None and p["genre"] == "clic" and self.veto18.observer(p["point"], effet, t):
            self.statistiques["zones_bloquees18"] += 1
        if p["menu"] and effet > TRANSITION18 and self.transition18 is None:
            self.transition18 = (p["plan"], t, p["avant"], False)

    # ------------------------------------------------------------------ prompts

    def _texte18(self, obs, t):
        notes = self.notes18
        playbook = " | ".join(f"{nom}: {notes[nom]}" for nom in ("MECHANICS", "STRATEGY", "AVOID") if notes.get(nom))
        mesures = [f"{cle} {100*median(v):.1f}%" for cle, v in self.verifies18.items()
                   if len(v) >= 2 and median(v) >= DELTA13B][:5]
        verifies = notes.get("VERIFIED_CONTROLS") or ", ".join(mesures) or "unknown"
        stable = (f"STATE: {self.etat_semantique}\nPlaybook: {playbook or 'read the scene'}\n"
                  f"VERIFIED_CONTROLS: {verifies}")
        held = obs.held or {}
        cours = "+".join([*(held.get("keys") or []), *(held.get("buttons") or [])]) or "none"
        lignes = [f"IN_FLIGHT: {cours}"]
        if self.dernier18 is None:
            lignes.append("LAST: unknown")
        else:
            plan, effet, stagnant = self.dernier18
            lignes.append(f"LAST: {' > '.join(plan)} -> " + (
                f"moved {100*effet:.1f}%" if effet >= DELTA13B and not stagnant else
                "NO_EFFECT (blocked or missed; choose a different direction, key or exact grid X,Y)"))
        if self.journal18.entrees and (self.discret18.actif or self.regime18.lisse < 2*CALME18):
            lignes.append("JOURNAL: "+self.journal18.texte())
            if boucle := self.journal18.boucle():
                lignes.append(f"LOOP_ALERT: {boucle[0]} <-> {boucle[1]} repeats; choose another direction or target")
                self.statistiques["loop_alert18"] += 1
        secteurs = self.veto18.secteurs(t)
        if secteurs:
            lignes.append("AVOID_NOW: click sectors "+" ".join(f"{x},{y}" for x, y in secteurs[-4:]))
        if self.vetoes18 is not None:
            lignes.append(f"VETOED: c{self.vetoes18[0]},{self.vetoes18[1]} was ignored; pick another target")
        if "c" in self.ops12 and self.cadre18 is not None and (self._fixe18(t) or t < 3.):
            if self.vue_candidats18 is None or fraction_mouvement12(self.vue_candidats18, self.precedent_visuel) > .025:
                self.candidats18 = tuple(boutons14b(self.cadre18))
                self.vue_candidats18 = self.precedent_visuel
            clics = [f"c{x},{y}" for x, y in self.candidats18 if not self.veto18.refuse((x, y), t)]
            if clics:
                lignes.append("MENU_CANDIDATES: "+" ".join(clics))
        return stable, "\n".join(lignes)

    # ------------------------------------------------------------------ actor

    def _flux18(self, signal, t, cadre, precedent, cote, pointeur, systeme, stable, dyn, schema):
        """Worker: resolves the signal when the plan closes, then keeps reading the see field."""
        debut = self.horloge18()
        texte, fin, premier, depart, plan_tot = "", None, None, None, None
        cache = tokens = 0

        def repondre(valeur):
            try:
                signal.set_result(valeur)
            except InvalidStateError:
                pass

        try:
            vue = rendre18(cadre, cote, grille=bool(self.ops12), pointeur=pointeur, precedent=precedent)
            if not hasattr(self.vlm, "opener"):
                texte, cache, tokens, fin = self.vlm(vue, dyn, systeme=systeme, stable=stable, schema=schema)
                see, plan = lire18(texte, fin)
                complet = 1000*(self.horloge18()-debut)
                self.sse14.append({"premier_token_ms": None, "plan_ms": None, "complet_ms": complet, "see": see,
                                   "plan": plan, "strict_complet": bool(plan), "finish": fin, "cote": cote,
                                   "tokens_cache": cache, "tokens_prompt": tokens, "t_s": t})
                repondre({"plan": plan, "ms": complet, "texte": texte, "fin": fin})
                return
            corps = {"model": "phase11-qwen", "temperature": 0, "max_tokens": 96, "stream": True,
                     "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
                     "response_format": schema,
                     "messages": [{"role": "system", "content": systeme}, {"role": "user", "content": [
                         {"type": "text", "text": stable+"\n"+dyn},
                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                              + base64.b64encode(encoder18(vue)).decode("ascii")}}]}]}
            requete = Request(self.vlm.url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
            with self.vlm.opener.open(requete, timeout=5) as flux:
                for evenement in evenements_sse14(flux):
                    if evenement.get("error"):
                        raise ValueError("stream error")
                    usage = evenement.get("usage") or {}
                    tokens = int(usage.get("prompt_tokens") or tokens)
                    cache = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or cache)
                    for choix in evenement.get("choices") or ():
                        fragment = (choix.get("delta") or {}).get("content") or ""
                        fin = choix.get("finish_reason") or fin
                        if not fragment:
                            continue
                        if premier is None:
                            premier = 1000*(self.horloge18()-debut)
                        texte += fragment
                        if len(texte) > 4096:
                            raise ValueError("stream too long")
                        if depart is None and (plan_tot := plan_partiel14(texte)) is not None:
                            depart = 1000*(self.horloge18()-debut)
                            repondre({"plan": plan_tot, "ms": depart, "texte": texte, "fin": "stop"})
            complet = 1000*(self.horloge18()-debut)
            see, plan = lire18(texte, fin)
            self.sse14.append({"premier_token_ms": premier, "plan_ms": depart, "complet_ms": complet, "see": see,
                               "plan": plan or plan_tot, "strict_complet": bool(plan), "finish": fin, "cote": cote,
                               "tokens_cache": cache, "tokens_prompt": tokens, "t_s": t})
            repondre({"plan": plan, "ms": complet, "texte": texte, "fin": fin})
        except Exception as exc:
            self.sse14.append({"plan_ms": depart, "complet_ms": 1000*(self.horloge18()-debut),
                               "erreur": type(exc).__name__, "strict_complet": False})
            if not signal.done():
                try:
                    signal.set_exception(exc)
                except InvalidStateError:
                    pass

    def _delai18(self):
        """Game time between an observation and the effect of the reply decided on it, on the 200 ms grid."""
        latence = median(list(self.latences_inference_ms)[-12:])/1000 if self.latences_inference_ms else .28
        return min(.6, max(.2, .2*math.ceil((latence+.04)/.2)))

    def _besoin18(self, t, reste):
        if self.attente18 is not None or self.cadre18 is None or self.emis18:
            return False
        if isinstance(self.restant18, (int, float)) and self.restant18 < DERNIER18:
            return False
        if self.rupture18 is not None and self.rupture18 >= self.derniere_demande18 and t-self.derniere_demande18 >= .39:
            return True
        p = self.programme18
        if p is None or p["effet_t"] is None:
            return reste <= FIN18
        if p["genre"] in {"maintien", "attente"}:
            return reste <= self._delai18()+.001
        # A tap, a click or a sequence is judged first, so the next frame sent shows its result.
        return reste <= FIN18 and (p["juge"] or t-p["effet_t"] >= p["duree"]+.39)

    def _demander18(self, obs, t, maintenant, largeur, hauteur):
        stable, dyn = self._texte18(obs, t)
        cote = self.regime18.cote
        rapide = cote == 576
        signal = Future()
        self.executant.submit(self._flux18, signal, t, self.cadre18, self.cadre_precedent18 if rapide else None, cote,
                              _curseur11((obs.held or {}).get("pointer")), self.systeme12, stable, dyn, self.schema13b)
        # An input sent on a fixed screen, a menu or an opening of unknown state may be the one that starts play.
        menu = (self._fixe18(t) or self.etat_semantique in {"MENU", "GAME_OVER"}
                or self.etat_semantique == "UNKNOWN" and self.start_macro18 is None and t < 10.)
        self.attente18 = (self.index_partie, t, maintenant, signal, menu)
        self.derniere_demande18 = t
        self.vetoes18 = None
        self.statistiques["demandes"] += 1
        self.statistiques[f"demandes_{cote}"] += 1
        return signal

    def _horizon18(self, plan):
        """(duration in ms, tap, kind) for a one-intent plan."""
        intention = intention13b(plan[0], self.cap.cles.values(), self.ops12) if len(plan) == 1 else None
        if intention is None:
            return HORIZON_NORMAL18, False, "sequence"
        cles, pointeur = intention
        if pointeur is None:
            if self.discret18.actif:
                return TAP18+PAUSE18, True, "tap"
            return self._maintien18(), False, "maintien"
        if pointeur[0] in {"c", "r"}:
            return (CLIC18, False, "clic") if not cles else (HORIZON_NORMAL18, False, "sequence")
        return (HORIZON_NORMAL18, False, "sequence") if pointeur[0] == "d" else (self._maintien18(), False, "maintien")

    def _maintien18(self):
        """A hold lasts one decision cycle in a moving scene, whatever image size the motion selects."""
        return HORIZON_RAPIDE18 if self.regime18.lisse >= CALME18 else HORIZON_NORMAL18

    def _appliquer18(self, obs, t, maintenant, largeur, hauteur):
        """Turn a resolved actor reply into the program to play, or into a skip."""
        partie, origine_t, origine, signal, menu = self.attente18
        self.attente18 = None
        try:
            reponse = signal.result(timeout=0)
        except (*ERREURS12, Depassement) as exc:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm.append(f"{type(exc).__name__} {exc}"[:240])
            return None
        if partie != self.index_partie:
            return None
        self.statistiques["reponses"] += 1
        self.statistiques["acteur_tronques"] += reponse["fin"] == "length"
        self.latences_inference_ms.append(reponse["ms"])
        plan = reponse["plan"]
        conforme = plan and (plan in (["wait"], ["continue"]) or all(
            p not in {"wait", "continue"} and self.grammaire13b.fullmatch(p) for p in plan))
        if not conforme:
            self.reponses_invalides.append(str(reponse["texte"])[:240])
            return None
        touches = self.cap.cles.values()
        plan = preparer_plan13c(plan, touches, self.ops12, self.journal18.bloquees(touches, self.ops12))
        duree, tap, genre = self._horizon18(plan)
        intention = intention13b(plan[0], touches, self.ops12) if len(plan) == 1 else None
        point = intention[1][1][0] if intention and intention[1] and intention[1][0] in {"c", "r"} else None
        action = compiler18(plan, self.cap, self.ops12, largeur, hauteur, (obs.held or {}).get("keys") or (),
                            horizon=duree, tap=tap)
        if action is None:
            self.reponses_invalides.append(str(reponse["texte"])[:240])
            return None
        self.statistiques["macros_strictes"] += 1
        self.statistiques["macros_compilees"] += 1
        self.reponses_valides.append(str(reponse["texte"])[:240])
        if t-origine_t > AGE_MAX18:
            self.statistiques["conseils_perimes"] += 1
            return None
        if point is not None and not intention[0] and self.veto18.refuse(point, t):
            self.statistiques["veto_clic18"] += 1
            self.vetoes18 = point
            return None
        self.actions_vlm12.append(" > ".join(plan))
        if action.tool == "skip":
            return action
        pas = action.params.get("steps", ())
        total = sum(p["duration_ms"] for p in pas)/1000 if pas else duree/1000
        self.ancien18, self.programme18 = self.programme18, {
            "plan": tuple(plan), "origine_t": origine_t, "genre": "attente" if action.tool == "wait" else genre,
            "clavier": bool(intention and intention[1] is None), "point": point, "duree": total, "effet_t": None,
            "avant": None, "debut": 0., "suite": 0., "juge": False, "clos": False, "menu": menu, "mesure": True}
        self.emis18 = True
        self.ages_application_ms.append(1000*(perf_counter()-origine))
        self.statistiques["macros_emises"] += 1
        self.statistiques["taps18"] += tap
        self.statistiques[f"horizon_{genre}18"] += 1
        return action

    # ------------------------------------------------------------------ coach

    def _vision_coach18(self, vues, cadre, systeme, texte):
        debut = perf_counter()
        images = [rendre18(image, 768) for image in (decoder18(jpeg) for jpeg in vues) if image is not None]
        if not hasattr(self.vlm, "opener"):
            rep = self.vlm(images[-1] if images else cadre, texte, systeme=systeme, stable="", coach=True)
            return *rep, 1000*(perf_counter()-debut)
        contenu = [{"type": "text", "text": texte}]
        for image in (*images, bandes18(cadre)):
            contenu.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64,"+base64.b64encode(encoder18(image)).decode("ascii")}})
        corps = {"model": "phase11-qwen", "temperature": 0, "max_tokens": 150,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "system", "content": systeme}, {"role": "user", "content": contenu}]}
        requete = Request(self.vlm.url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
        with self.vlm.opener.open(requete, timeout=12) as reponse:
            sortie = json.load(reponse)
        usage = sortie.get("usage") or {}
        choix = sortie["choices"][0]
        return (choix["message"].get("content") or "",
                int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                int(usage.get("prompt_tokens") or 0), choix.get("finish_reason"), 1000*(perf_counter()-debut))

    def _recevoir_coach18(self, t, maintenant):
        if self.coach_venir is None or not self.coach_venir[-1].done():
            return
        partie, origine_t, futur = self.coach_venir
        self.coach_venir = None
        try:
            texte, cache, tokens, fin, ms = futur.result()
        except ERREURS12:
            self.statistiques["coach_erreurs"] += 1
            return
        self.latences_coach_ms.append(ms)
        self.statistiques["coach_reponses"] += 1
        self.statistiques["coach_tokens_cache"] += cache
        self.statistiques["coach_tokens_prompt"] += tokens
        self.statistiques["coach_tronques"] += fin == "length"
        notes = lire_coach18(texte, self.notes18) if partie == self.index_partie and t-origine_t <= 12. else None
        if notes is None:
            self.statistiques["coach_ecartes"] += 1
            return
        self.notes18 = notes
        self.etat_semantique, self.etat_coach18 = notes["STATE"], (notes["STATE"], t)
        self.verrou18 = notes["STATE"] in {"MENU", "GAME_OVER"}
        self.playbook = " | ".join(f"{nom}: {notes[nom]}" for nom in CHAMPS18[:3] if notes.get(nom))
        self.historique18.append((round(t, 1), notes["STATE"], notes.get("STRATEGY", "")[:100]))
        self.statistiques["coach_appliques"] += 1

    def _coach18(self, obs, t, maintenant):
        """The coach runs on the second server slot. It never waits for the actor and the actor never waits for it."""
        if self.coach_pool is None or self.coach_venir is not None or self.cadre18 is None or len(self.memoire13b) < 2:
            return
        reprise = self.verrou18 and t-self.derniere_activite18 < .45 and self.regime18.lisse >= 2*CALME18
        alerte = self.etat_semantique == "GAME_OVER" or reprise or self.sans_effet18 >= 3 and self._fixe18(t)
        if t < (self.dernier_coach+COACH_ALERTE18 if alerte else self.prochain_coach):
            return
        cadres = list(self.memoire13b)
        vues = tuple(dict.fromkeys(min(cadres, key=lambda c: abs(c[0]-(t-age)))[1] for age in (8., 3., 0.)))
        notes = " | ".join(f"{nom}: {valeur}" for nom, valeur in self.notes18.items() if valeur) or "none"
        texte = (f"Previous notes: {notes}\nInput journal: {self.journal18.texte() or 'none'}\n"
                 f"Seconds without visible change: {t-self.derniere_activite18:.1f}")
        commun = self.systeme12.split("\n", 1)[1]
        self.coach_venir = (self.index_partie, t, self.coach_pool.submit(
            self._vision_coach18, vues, self.cadre18, COACH_SYSTEME18+"\n"+commun, texte))
        self.dernier_coach, self.prochain_coach = t, t+COACH18
        self.statistiques["coach_alertes18"] += alerte
        self.statistiques["coach_demandes"] += 1
        self.statistiques["coach_pendant_acteur18"] += self.attente18 is not None

    # ------------------------------------------------------------------ start, restart, unstick

    def _relancer18(self, obs, t, largeur, hauteur, reste):
        """Replay the input that started play before, then the restart keys of the brief."""
        if self.etat_semantique not in {"MENU", "GAME_OVER"} or not (self._fixe18(t) or self.journal18.boucle()):
            return None
        plan = self.start_macro18
        if plan and self.rejeux18 >= REJEUX18:
            self.start_macro18 = plan = None
            self.statistiques["start_macro_oublie18"] += 1
        if plan and t-self.derniere_relance13b >= 5.:
            intention = intention13b(plan[0], self.cap.cles.values(), self.ops12) if len(plan) == 1 else None
            point = intention[1][1][0] if intention and intention[1] and intention[1][0] in {"c", "r"} else None
            if point is None or not self.veto18.refuse(point, t):
                duree, tap, genre = self._horizon18(list(plan))
                action = compiler18(list(plan), self.cap, self.ops12, largeur, hauteur, horizon=duree, tap=tap)
                if action is not None and action.tool != "skip":
                    self.derniere_relance13b = t
                    self.rejeux18 += 1
                    self.statistiques["relances_macro18"] += 1
                    return self._programmer18(action, plan, t, genre, intention, point, duree)
        if self.sans_effet18 >= 3 and t-self.derniere_activite18 >= 4.:
            action = super()._proposer_relance13b(t, largeur, hauteur, 0.)
            if action is not None:
                plan = (self.relance13b[(self.statistiques["relances_brief13b"]-1) % len(self.relance13b)],)*2
                return self._programmer18(action, plan, t, "sequence", None, None, 350)
        return None

    def _programmer18(self, action, plan, t, genre, intention, point, duree):
        pas = action.params.get("steps", ())
        total = sum(p["duration_ms"] for p in pas)/1000 if pas else duree/1000
        self.ancien18, self.programme18 = self.programme18, {
            "plan": tuple(plan), "origine_t": t, "genre": genre, "clavier": bool(intention and intention[1] is None),
            "point": point, "duree": total, "effet_t": None, "avant": None, "debut": 0., "suite": 0., "juge": False,
            "clos": False, "menu": True, "mesure": False}
        self.emis18 = True
        self.actions_vlm12.append(" > ".join(plan))
        return action

    def _debloquer18(self, obs, t, largeur, hauteur, reste):
        """Last resort on a screen frozen for four seconds after three inputs without effect."""
        if self.sans_effet18 < 3 or t-self.derniere_activite18 < 4. or t-self.dernier_deblocage18 < 4.:
            return None
        choix = [(cle,) for cle in dict.fromkeys((*self.relance13b, *self.cap.redemarrage))]
        if self.cap.clic_demarrage and "c" in self.ops12:
            choix.append(("c500,500",))
        if not choix:
            return None
        plan = choix[self.deblocages18 % len(choix)]
        duree, tap, genre = self._horizon18(list(plan))
        action = compiler18(list(plan), self.cap, self.ops12, largeur, hauteur, horizon=TAP18+PAUSE18,
                            tap=not plan[0].startswith("c"))
        if action is None or action.tool == "skip":
            return None
        self.dernier_deblocage18 = t
        self.deblocages18 += 1
        self.statistiques["unstick18"] += 1
        return self._programmer18(action, plan, t, "tap" if not plan[0].startswith("c") else "clic", None, None, 150)

    # ------------------------------------------------------------------ loop

    def _step10(self, obs, tools, maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        self.tour += 1
        self.dernier_temps = t = float(obs.elapsed_s)
        largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
        self.statistiques["decisions"] += 1
        self.restant18 = obs.info.get("remaining_s")
        if self.cap is None:
            self._init13b(obs, tools)
            self.regime18 = Regime18(self.ops12)
            if regle := regle_score18(obs.info.get("description", "")):
                self.systeme12 += "\nSCORE_RULE: "+regle
        delta, vue = self._observer18(obs, t)
        self._suivre18(obs, t, delta, vue)
        self._recevoir_coach18(t, maintenant)
        self._etat18(t)
        self.regime18.observer(delta, t, lisible=self._lisible18(t))
        reste = max(0., float(obs.program_left_s))
        action = None
        if self.attente18 is not None and self.attente18[3].done():
            self.statistiques["reprises_async18"] += 1
            action = self._appliquer18(obs, t, maintenant, largeur, hauteur)
        du = action is None and self._besoin18(t, reste)
        if du:
            # On a frozen screen a learned start input or a restart key takes the slot of the actor.
            action = (self._relancer18(obs, t, largeur, hauteur, reste)
                      or self._debloquer18(obs, t, largeur, hauteur, reste))
        if du and action is None:
            signal = self._demander18(obs, t, maintenant, largeur, hauteur)
            self._coach18(obs, t, maintenant)
            try:
                signal.result(timeout=self.attente_sync18)
            except Depassement:
                self.statistiques["attentes_depassees18"] += 1
            except Exception:
                pass
            if signal.done():
                self.statistiques["plans_synchrones18"] += 1
                action = self._appliquer18(obs, t, maintenant, largeur, hauteur)
        else:
            self._coach18(obs, t, maintenant)
        if action is None:
            action = Action("skip", {}, {"phase": "attente18" if self.attente18 is not None else "continuite18"})
        return self._commander10(action)

    def fermer18(self):
        """Stop both workers. A stream still being read finishes first."""
        for groupe in (self.executant, self.coach_pool):
            if groupe is not None:
                groupe.shutdown(wait=True, cancel_futures=True)
