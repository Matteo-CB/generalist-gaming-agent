"""Phase 19: the Phase 18 actor, controllers written by the same 125B on its second slot, CPU motion cues
and an endurance layer (opening-screen return, confirmed start, autopsy of each life)."""
from __future__ import annotations

import ast
import json
from collections import deque
from concurrent.futures import TimeoutError as Depassement
from functools import partial
from statistics import median
from time import perf_counter
from urllib.request import Request

from agent.autopilot15 import pixels15
from agent.phase12 import fraction_mouvement12
from agent.phase16a import synthese16
from agent.phase16b import pixels16b
from agent.phase17c import VALIDATION17C, Architecte17C, Capture17C, Pilot17C, compile_pilot17c, lag17c
from agent.phase18 import (
    CALME18, COACH18, COACH_ALERTE18, COACH_SYSTEME18, PAUSE18, TAP18, TRANSITION18, AgentPhase18, compiler18,
    regle_score18,
)
from agent.perception19 import Mouvement19, gris19, ressemblance19
from agent.protocole import Action
from agent.sandbox16 import Handoff16, SandboxError16
from agent.sandbox17c import Sandbox17C
from agent.vision16 import direction16
from agent.vision18 import Regime18


CONFIRMATION19 = 1.5
MOUVEMENT_DEPART19 = .5
OBSERVATIONS19 = 70
ECART_SYNTHESE19 = 20.
SYNTHESES19 = 4
SCENE19 = .25
OUVERTURE19 = .97
QUITTEE19 = .80
RETOUR_OUVERTURE19 = 1.
DEBUT_RETOUR19 = 8.
BUDGET19_MS = 25.
EJECTIONS19 = 3
VIE_REFERENCE19 = 30.
BLOCAGE_REJET19 = 30.
VIE_MIN19 = 3.
RELANCE_FIN19 = 1.5
ECART_RELANCE19 = 3.
REANCRAGE19 = .5
REANCRAGE_MIN19 = .12
LIGNES19 = {"type": "array", "minItems": 1, "maxItems": 16, "items": {"type": "string", "maxLength": 110}}
SOURCE19 = "source containing def step(frame, api, mem)"
LIGNES_TEXTE19 = ("lines: the source of def step(frame, api, mem), one Python line per array item, each item keeping "
                  "its leading spaces for indentation")


class Sandbox19(Sandbox17C):
    """The Phase 17C sandbox, with the line and the reason of a syntax error in its diagnostic."""

    def __init__(self, source):
        if type(source) is str:
            try:
                ast.parse(source)
            except SyntaxError as exc:
                raise SandboxError16(f"Invalid Python syntax at line {exc.lineno}: {exc.msg}") from exc
            except RecursionError as exc:
                raise SandboxError16("Invalid Python syntax") from exc
        super().__init__(source)


class Architecte19(Architecte17C):
    """The 17C controller architect served by the 125B. The source travels as one array item per line."""

    def __init__(self, url, opener, *, modele="phase11-qwen", delai=20.):
        super().__init__()
        self.url, self.opener, self.modele, self.delai = url, opener, modele, delai
        self.journal = []

    def controller_schema(self, schema):
        schema = super().controller_schema(schema)
        for option in schema.get("oneOf", ()):
            proprietes = option.get("properties", {})
            if "source" in proprietes:
                option["properties"] = {("lines" if k == "source" else k): (LIGNES19 if k == "source" else v)
                                        for k, v in proprietes.items()}
                option["required"] = ["lines" if k == "source" else k for k in option.get("required", ())]
        return schema

    def controller_instructions(self, instruction, cap, ops, geometry):
        return super().controller_instructions(instruction, cap, ops, geometry).replace(SOURCE19, LIGNES_TEXTE19)

    def prepare(self, images, clusters, cap, ops, brief, scene, geometry):
        proposer = super().prepare(images, clusters, cap, ops, brief, scene, geometry)

        def ancrer(diagnostic, precedent):
            return reancrer19(proposer(diagnostic, precedent), clusters, scene, self.journal)
        return ancrer

    def request(self, text, images, limit, schema=None):
        data = {"model": self.modele, "temperature": 0, "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "text", "text": text}, *images]}]}
        if schema:
            data["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "bounded_controller", "strict": True, "schema": schema}}
        debut = perf_counter()
        entree = {}
        try:
            requete = Request(self.url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
            with self.opener.open(requete, timeout=self.delai) as reponse:
                valeur = json.load(reponse)
            choix = valeur["choices"][0]
            entree["jetons"] = int((valeur.get("usage") or {}).get("completion_tokens") or 0)
            if choix.get("finish_reason") == "length":
                raise ValueError("Architect output was truncated")
            return lignes_vers_source19(choix["message"].get("content") or "")
        except Exception as exc:
            entree["erreur"] = type(exc).__name__
            raise
        finally:
            entree["ms"] = 1000*(perf_counter()-debut)
            self.journal.append(entree)


def entete19(source):
    """Add the step header the 125B often leaves out, indenting a body written at column zero."""
    if source.lstrip().startswith("def step("):
        return source
    lignes = [l for l in source.split("\n") if l.strip()]
    if lignes and not all(l[:1].isspace() for l in lignes):
        lignes = ["    "+l for l in lignes]
    return "\n".join(["def step(frame, api, mem):", *lignes])


def lignes_vers_source19(texte):
    """Rewrite a controller reply carrying `lines` into the `source` field the 17C validation reads."""
    try:
        objet = json.loads(texte)
    except (TypeError, ValueError):
        return texte
    if type(objet) is dict and isinstance(objet.get("lines"), list) and all(type(x) is str for x in objet["lines"]):
        lignes = objet.pop("lines")
        objet["source"] = entete19("\n".join(lignes))
        return json.dumps(objet, ensure_ascii=False)
    return texte


def reancrer19(texte, clusters, scene, journal):
    """Anchor a Python controller on the most causal body when the chosen one barely answered the commands."""
    try:
        objet = json.loads(texte)
    except (TypeError, ValueError):
        return texte
    if type(objet) is not dict or objet.get("mode") != "python" or scene.get("camera_centered"):
        return texte
    corps = [c for c in clusters if not c.in_hud]
    meilleur = max(corps, key=lambda c: c.causal_motion, default=None)
    choisi = next((c for c in clusters if c.identifiant == objet.get("avatar_id")), None)
    if (meilleur is None or meilleur.causal_motion < REANCRAGE_MIN19 or choisi is meilleur
            or (choisi is not None and not choisi.in_hud and choisi.causal_motion >= REANCRAGE19*meilleur.causal_motion)):
        return texte
    journal.append({"reancre": f"{objet.get('avatar_id')}->{meilleur.identifiant}", "ms": 0.})
    objet["avatar_id"] = meilleur.identifiant
    return json.dumps(objet, ensure_ascii=False)


def synthese19(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief):
    return synthese16(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief,
                      pilot_factory=partial(Pilot17C, cap=cap), compiler=compile_pilot17c, pixels=pixels16b,
                      geometry_pixels=lambda jpeg: pixels15(jpeg, 288), require_pointer=bool(ops),
                      max_ms=VALIDATION17C, sandbox=Sandbox19)


class AgentPhase19(AgentPhase18):
    fabrique_architecte19 = None

    def etat13b(self):
        super().etat13b()
        self.mouvement19 = Mouvement19()
        self.ouverture19 = None
        self.ouverture_depuis19 = None
        self.quittee19 = False
        self.joue19 = False
        self.rejeu19 = Capture17C()
        self.futur19 = None
        self.pilote19 = None
        self.pilote_vie19 = False
        self.ejections19 = 0
        self.dernier_synth19 = -99.
        self.syntheses19 = 0
        self.bloque19 = -99.
        self.essais19 = deque(maxlen=24)
        self.raisons19 = deque(maxlen=24)
        self.vies_acteur19 = []
        self.vies_pilote19 = []
        self.debut_vie19 = 0.
        self.etat_precedent19 = "UNKNOWN"
        self.autopsie19 = None
        self.debut_fin19 = None
        self.etats19 = {}
        self.ms_pilote19 = deque(maxlen=256)

    # ------------------------------------------------------------------ perception and endurance

    def _observer19(self, obs, t, delta):
        self.mouvement19.observer(self.cadre18, t)
        gris = gris19(self.cadre18)
        if self.ouverture19 is None and gris is not None:
            self.ouverture19 = gris
        ressemblance = ressemblance19(gris, self.ouverture19)
        # Only an opening screen that play really left (a title, a menu) can be recognised on return.
        self.quittee19 = self.quittee19 or (gris is not None and ressemblance < QUITTEE19)
        if self.quittee19 and ressemblance >= OUVERTURE19 and t >= DEBUT_RETOUR19:
            self.ouverture_depuis19 = self.ouverture_depuis19 if self.ouverture_depuis19 is not None else t
        else:
            self.ouverture_depuis19 = None
        if obs.image and self.pilote19 is None and self.futur19 is None and self._jeu19():
            if delta > SCENE19:
                self.rejeu19 = Capture17C()
            self.rejeu19.ajouter(t, obs.image, direction16((obs.held or {}).get("keys") or ()))

    def _jeu19(self):
        return self.etat_semantique not in {"MENU", "GAME_OVER", "SHOP"}

    def _retour_ouverture19(self, t):
        return self.ouverture_depuis19 is not None and t-self.ouverture_depuis19 >= RETOUR_OUVERTURE19

    def _fixe18(self, t):
        # The opening screen seen again is a title screen, even when it animates.
        return super()._fixe18(t) or self._retour_ouverture19(t)

    def _etat19(self, t):
        if self.etat_semantique == "PLAYING":
            self.joue19 = True
        if self.joue19 and self._jeu19() and self._retour_ouverture19(t):
            self.etat_semantique = "MENU"
            self.statistiques["retour_ouverture19"] += 1
        etat, avant = self.etat_semantique, self.etat_precedent19
        self.etats19[etat] = self.etats19.get(etat, 0)+1
        if etat == "GAME_OVER" and avant != "GAME_OVER":
            self.debut_fin19 = t
            self._fin_vie19(t)
        if etat == "PLAYING" and avant in {"MENU", "GAME_OVER", "SHOP"}:
            self.debut_vie19 = t
            self.pilote_vie19 = False
        self.etat_precedent19 = etat

    def _fin_vie19(self, t):
        duree = t-self.debut_vie19
        if duree < VIE_MIN19:
            # A verdict that flips back within seconds is a misread screen, not a life.
            self.statistiques["vies_breves19"] += 1
            return
        self.autopsie19 = duree
        self.statistiques["vies19"] += 1
        if not self.pilote_vie19:
            self.vies_acteur19.append(duree)
            return
        self.vies_pilote19.append(duree)
        reference = median(self.vies_acteur19) if self.vies_acteur19 else VIE_REFERENCE19
        if self.pilote19 is not None and duree < reference:
            # A controller that dies sooner than the actor does is withdrawn: the actor takes the game back.
            self.raisons19.append(f"mort_precoce {duree:.0f}s<{reference:.0f}s")
            self.statistiques["retraits19"] += 1
            self.pilote19 = None
            self.bloque19 = t+BLOCAGE_REJET19

    def _suivre18(self, obs, t, delta, vue):
        """The start input is confirmed only when the scene it opened moved during a 1.5 s window."""
        transition, self.transition18 = self.transition18, None
        if transition is not None:
            plan, instant, avant, mobile = transition
            if delta >= CALME18 and t-instant >= MOUVEMENT_DEPART19:
                mobile = True
            if t-instant >= CONFIRMATION19-.001:
                tenu = vue is not None and fraction_mouvement12(avant, vue) > TRANSITION18
                menu = max(self.see_menu18, self.see_fin18) >= instant-.001 or self._retour_ouverture19(t)
                transition = None
                if mobile and tenu and not menu:
                    self.start_macro18, self.rejeux18 = plan, 0
                    self.statistiques["start_macro18"] += 1
                    self.verrou18 = False
                    if self.etat_semantique in {"MENU", "GAME_OVER", "UNKNOWN"}:
                        self.etat_semantique = "PLAYING"
                elif tenu and not mobile:
                    self.statistiques["depart_sans_mouvement19"] += 1
            else:
                transition = (plan, instant, avant, mobile)
        super()._suivre18(obs, t, delta, vue)
        if transition is not None:
            # The pending start input keeps its place: Phase 18 opens a new one only when none is pending.
            self.transition18 = transition

    def _relancer18(self, obs, t, largeur, hauteur, reste):
        """Phase 18 restart, plus the restart key of the brief 1.5 s into a game over when no start input is known."""
        action = super()._relancer18(obs, t, largeur, hauteur, reste)
        if (action is not None or self.etat_semantique != "GAME_OVER" or self.start_macro18 or not self.relance13b
                or self.debut_fin19 is None or t-self.debut_fin19 < RELANCE_FIN19
                or t-self.derniere_relance13b < ECART_RELANCE19):
            return action
        cle = self.relance13b[self.statistiques["relances_fin19"] % len(self.relance13b)]
        action = compiler18([cle], self.cap, self.ops12, largeur, hauteur, horizon=TAP18+PAUSE18, tap=True)
        if action is None or action.tool == "skip":
            return None
        self.derniere_relance13b = t
        self.statistiques["relances_fin19"] += 1
        return self._programmer18(action, (cle,), t, "tap", None, None, TAP18+PAUSE18)

    def _texte18(self, obs, t):
        stable, dyn = super()._texte18(obs, t)
        if (ligne := self.mouvement19.texte()) and not self.discret18.actif:
            dyn += "\n"+ligne
            self.statistiques["mouvement19"] += 1
        return stable, dyn

    def _coach18(self, obs, t, maintenant):
        """The 18 coach, which also performs the autopsy of a finished life. It yields its slot to a synthesis."""
        if self.futur19 is not None:
            return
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
        vies = [round(v) for v in (*self.vies_acteur19, *self.vies_pilote19)]
        if vies:
            texte += f"\nLives so far (seconds each): {vies[-6:]}"
        if self.autopsie19 is not None:
            texte += (f"\nAUTOPSY: a life just ended after {self.autopsie19:.0f} s. In AVOID name the most likely "
                      "cause visible in the frames; in STRATEGY say how to survive longer next life.")
            self.autopsie19 = None
            self.statistiques["autopsies19"] += 1
        commun = self.systeme12.split("\n", 1)[1]
        self.coach_venir = (self.index_partie, t, self.coach_pool.submit(
            self._vision_coach18, vues, self.cadre18, COACH_SYSTEME18+"\n"+commun, texte))
        self.dernier_coach, self.prochain_coach = t, t+COACH18
        self.statistiques["coach_alertes18"] += alerte
        self.statistiques["coach_demandes"] += 1
        self.statistiques["coach_pendant_acteur18"] += self.attente18 is not None

    # ------------------------------------------------------------------ controller written by the 125B

    def _architecte19(self):
        if self.fabrique_architecte19 is not None:
            return self.fabrique_architecte19()
        if not hasattr(self.vlm, "opener"):
            return None
        return Architecte19(self.vlm.url, self.vlm.opener)

    def _prechauffer19(self):
        """One small grammar-constrained request at the first tick, so no first synthesis stalls the server."""
        if getattr(self, "prechauffe19", False) or self.coach_pool is None:
            return
        architecte = self._architecte19()
        if architecte is None:
            return
        self.prechauffe19 = True
        schema = {"type": "object", "additionalProperties": False, "required": ["mode", "lines"],
                  "properties": {"mode": {"const": "python"}, "lines": LIGNES19}}

        def chauffer():
            try:
                architecte.request("Return mode python and one line: def step(frame, api, mem): return 'wait'", [],
                                   64, schema)
            except Exception:
                pass

        self.coach_pool.submit(chauffer)

    def _lancer19(self, obs, t, largeur, hauteur):
        if (self.pilote19 is not None or self.futur19 is not None or self.coach_pool is None or not self._jeu19()
                or self.coach_venir is not None or len(self.rejeu19.observations) < OBSERVATIONS19
                or t-self.dernier_synth19 < ECART_SYNTHESE19 or t < self.bloque19 or self.syntheses19 >= SYNTHESES19):
            return
        architecte = self._architecte19()
        if architecte is None:
            return
        brief = str(obs.info.get("description", ""))+"\n"+str(obs.info.get("controls", ""))
        if self.playbook:
            brief += "\nLive tactical feedback: "+self.playbook[:220]
        rejeu, self.rejeu19 = self.rejeu19, Capture17C()
        self.syntheses19 += 1
        self.dernier_synth19 = t
        self.statistiques["syntheses19"] += 1
        self.futur19 = (self.index_partie, self.coach_pool.submit(
            self._ecrire19, architecte, rejeu, self.cap, dict(self.ops12), (largeur, hauteur), brief))

    @staticmethod
    def _ecrire19(architecte, rejeu, cap, ops, viewport, brief):
        lag = lag17c(rejeu)
        echantillon = rejeu.preparer(lag)
        if echantillon is None:
            return None, [], 0., lag, []
        pilote, essais, ms = synthese19(architecte, *echantillon, cap, ops, viewport, brief)
        return pilote, essais, ms, lag, list(getattr(architecte, "journal", ()))

    def _recevoir19(self, t):
        if self.futur19 is None or not self.futur19[1].done():
            return
        partie, futur = self.futur19
        self.futur19 = None
        try:
            pilote, essais, ms, lag, journal = futur.result()
        except Exception as exc:
            self.statistiques["synthese_erreurs19"] += 1
            self.raisons19.append(f"synthese {type(exc).__name__}")
            return
        for essai in essais:
            self.essais19.append({"valide": bool(essai.get("valide")), "mode": essai.get("mode"),
                                  "diagnostic": str(essai.get("diagnostic") or "")[:160],
                                  "reponse": str(essai.get("reponse") or "")[:900]})
        self.statistiques["ecriture_ms19"] += round(sum(e.get("ms", 0.) for e in journal))
        self.statistiques["requetes_architecte19"] += sum("reancre" not in e for e in journal)
        self.statistiques["reancrages19"] += sum("reancre" in e for e in journal)
        if partie != self.index_partie or pilote is None:
            self.statistiques["syntheses_sans_pilote19"] += 1
            return
        pilote.confirm_ticks = 2+lag
        self.pilote19, self.ejections19 = pilote, 0
        self.statistiques["pilotes_valides19"] += 1

    def _piloter19(self, obs, t, largeur, hauteur, delta):
        pilote = self.pilote19
        if pilote is None or not self._jeu19() or delta > SCENE19 or not obs.image:
            return None
        debut = perf_counter()
        try:
            if self.attente18 is not None:
                # The controller owns the input: an actor reply still in flight is dropped.
                self.attente18 = None
                self.statistiques["acteur_abandonne19"] += 1
            recu = obs.last_action or {}
            precedent = self.derniere_action10
            if (recu.get("ok") is True and recu.get("tool") == "sequence" and precedent is not None
                    and precedent.meta.get("phase") == "pilote19"):
                pilote.acked = True
            images = obs.frames or ()
            avant = None
            if len(images) >= 2 and .015 <= t-images[-2][0] <= .3 and images[-2][1]:
                avant = images[-2][0], pixels16b(images[-2][1])
            plan, _ = pilote.plan(pixels16b(obs.image), t, intermediate=avant)
            action = compile_pilot17c(pilote.profile, plan, self.cap, self.ops12, largeur, hauteur)
        except (SandboxError16, KeyError, ValueError, TypeError, IndexError) as exc:
            return self._rendre19(obs, str(exc) if isinstance(exc, Handoff16) else f"invalide {type(exc).__name__}")
        ms = 1000*(perf_counter()-debut)
        self.ms_pilote19.append(ms)
        self.ejections19 = self.ejections19+1 if ms >= BUDGET19_MS else 0
        if self.ejections19 >= EJECTIONS19:
            return self._rendre19(obs, "budget")
        self.pilote_vie19 = True
        self.programme18, self.ancien18, self.emis18 = None, None, False
        self.statistiques["pilote_decisions19"] += 1
        if action is None:
            return Action("skip", {}, {"phase": "pilote19_continuite"})
        return Action(action.tool, action.params, {"phase": "pilote19"})

    def _rendre19(self, obs, raison):
        """Hand the game back to the actor, releasing any input the controller still holds."""
        self.raisons19.append(raison[:60])
        self.statistiques["rendus19"] += 1
        self.pilote19 = None
        held = obs.held or {}
        if (held.get("keys") or held.get("buttons")) and "wait" in self.cap.outils:
            return Action("wait", {"duration_ms": 50, "release_inputs": True}, {"phase": "rendu19"})
        return None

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
        self._prechauffer19()
        delta, vue = self._observer18(obs, t)
        self._observer19(obs, t, delta)
        self._suivre18(obs, t, delta, vue)
        self._recevoir_coach18(t, maintenant)
        self._etat18(t)
        self._etat19(t)
        self.regime18.observer(delta, t, lisible=self._lisible18(t))
        self._recevoir19(t)
        self._lancer19(obs, t, largeur, hauteur)
        action = self._piloter19(obs, t, largeur, hauteur, delta)
        if action is not None:
            self._coach18(obs, t, maintenant)
            return self._commander10(action)
        reste = max(0., float(obs.program_left_s))
        if self.attente18 is not None and self.attente18[3].done():
            self.statistiques["reprises_async18"] += 1
            action = self._appliquer18(obs, t, maintenant, largeur, hauteur)
        du = action is None and self._besoin18(t, reste)
        if du:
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

    def bilan19(self):
        """Phase 19 counters of the current game, for the benchmark instrumentation."""
        return {"etats": dict(self.etats19), "vies_acteur": [round(v, 1) for v in self.vies_acteur19],
                "vies_pilote": [round(v, 1) for v in self.vies_pilote19], "raisons": list(self.raisons19),
                "essais": list(self.essais19), "pilote_actif": self.pilote19 is not None,
                "pilote_ms_p50": median(self.ms_pilote19) if self.ms_pilote19 else None}
