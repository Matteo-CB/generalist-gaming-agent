"""Phase 20: the Phase 19 agent with a causal avatar tracker under its written controllers, verified controls
probed at the start of play, a controller that is withdrawn when it progresses less than the actor, and its
rewrite (v1, v2, v3...) from its own source and the measured outcome."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from functools import partial
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from urllib.request import Request

import numpy as np

from agent.autopilot15 import pixels15
from agent.perception20 import Progres20, Suivi20, grille20
from agent.phase16a import synthese16
from agent.phase16b import pixels16b
from agent.phase17c import VALIDATION17C, Capture17C, Pilot17C, compile_pilot17c, lag17c
from agent.phase18 import compiler18
from agent.phase19 import SCENE19, AgentPhase19, Architecte19, Sandbox19, lignes_vers_source19, reancrer19
from agent.protocole import Action
from agent.sandbox16 import SandboxError16
from agent.vision16 import direction16


METHODES20 = frozenset({"player", "objects", "threats", "targets", "key_toward"})
OBSERVATIONS20 = 60          # frames of play before a first controller is written
ECART_SYNTHESE20 = 15.       # seconds between two syntheses
SYNTHESES20 = 8              # per game: v1 and its rewrites over ten minutes
TEMPERATURES20 = (0., .2, .35)
FENETRE_AB20 = 20.           # seconds a controller plays before it is compared with the actor
REVUE_AB20 = 10.             # then every this many seconds
RAPPORT_AB20 = .6            # withdrawn below this share of the actor's progress rate
PLANCHER_AB20 = 1.           # progress events per minute under which a rate is not a reference
STAGNATION20 = 30.           # seconds without any progress event before a controller is withdrawn
BLOCAGE_AB20 = 10.
SONDES20 = 3                 # rounds of control probing per game
SONDE_MS20 = 300
SONDE_REPOS_MS20 = 200
SONDE_DEBUT20 = 1.           # seconds into a life before probing
DIRECTIONS20 = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s")
API20 = (" Extra API, preferred when present: api.player() returns the tracked avatar (x,y) in frame pixels; "
         "api.objects() returns moving bodies as rows x,y,vx,vy,area,ttc nearest first (ttc 99 when not "
         "approaching); api.threats() returns the rows that will reach the avatar within three seconds, soonest "
         "first; api.targets() returns bodies at rest, nearest first; api.key_toward((x,y)) returns the legal key "
         "or 'k1+k2' pair that moves the avatar toward that point according to VERIFIED_KEY_EFFECTS (the keys "
         "may be remapped: never assume ArrowLeft moves left), or 'wait' when already there.")


REFUTATION20 = 6.            # seconds in a menu or game-over state before the verdict is tested with keys
REFUTATION_ECART20 = 20.     # seconds between two tests of the same blocked state
REFUTE20 = 30.               # seconds a refuted verdict is ignored
APPUI20 = re.compile(r"\b(?:press(?:ing|es)?|hold(?:ing)?|tap|hit|keys?)\s+(?:the\s+)?([0-9A-Za-z])\b(?!\s+(?:key|button)\b)",
                     re.I)
SUITE20 = re.compile(r"(?:\bor\b|\band\b|,|/)\s*([0-9A-Z])\b(?![\w'])")


def completer_controles20(controles, cles):
    """Controls text with a plain supplement for the keys the brief names in a wording the capability parser
    missed (arrow keys, single digits or letters after press, hold or tap), plus Space and Enter, which confirm
    menus, dialogs and tutorials in most games. `cles` are the keys already recognised."""
    connues = {str(k).casefold() for k in cles}
    ajouts = []
    if re.search(r"\barrows?\b", controles, re.I) and not any(k.startswith("arrow") for k in connues):
        ajouts.append("Use the arrow keys.")
    nommees = []
    for phrase in re.split(r"[.;\n]", controles):
        trouvees = [m[1] for m in APPUI20.finditer(phrase)]
        if trouvees:
            trouvees += [m[1] for m in SUITE20.finditer(phrase)]
        nommees += [k for k in trouvees if k.casefold() not in connues and k.casefold() not in {"a", "i"}]
    ajouts += [f"Press {k}." for k in dict.fromkeys(k.upper() if k.isalpha() else k for k in nommees)]
    confirmer = [k for k in ("Space", "Enter") if k.casefold() not in connues]
    if confirmer:
        ajouts.append("Press "+" or ".join(confirmer)+" to confirm a menu, dialog or tutorial screen.")
    return controles+(" "+" ".join(ajouts) if ajouts else "")


def empreinte20(rgb):
    """Identity of a controller frame, to look up the position the tracker recorded for it."""
    return hashlib.blake2b(np.ascontiguousarray(rgb[::8, ::8]).tobytes(), digest_size=8).digest()


def nom_direction20(dx, dy):
    return ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")


def texte_controles20(table):
    """One prompt line from the verified controls, or an empty string."""
    effets = [f"{k}={nom_direction20(v['dx'], v['dy'])}" for k, v in table.items() if v["effect"] == "moved_avatar"]
    sourds = [k for k, v in table.items() if v["effect"] == "no_op"]
    if not effets:
        return ""
    return "KEY_EFFECTS (measured on the avatar): "+" ".join(effets)+(
        "; no effect: "+" ".join(sourds) if sourds else "")


class Sandbox20(Sandbox19):
    @staticmethod
    def valid_attribute(node):
        if isinstance(node.value, ast.Name) and node.value.id == "api" and node.attr in METHODES20:
            return True
        return Sandbox19.valid_attribute(node)


class Pilot20(Pilot17C):
    """The 17C pilot located by the causal tracker: recorded positions on the dry-run frames, the live
    tracker in play, and the colour template only as a fallback."""

    def __init__(self, profile, clusters, geom, scene, warm, *, cap, positions=None, controles=None):
        super().__init__(profile, clusters, geom, scene, warm, cap=cap)
        self.cap20 = cap
        self.positions20 = positions or {}
        self.controles20 = dict(controles or {})    # key -> (dx, dy), unit vectors on the screen
        self.direct20 = None                        # in play: callable returning (position 0..1 or None, bodies)
        self.suivis20 = self.replis20 = 0

    def locate(self, rgb, gray):
        if not self.scene["camera_centered"]:
            point = self.direct20()[0] if self.direct20 is not None else self.positions20.get(empreinte20(rgb))
            if point is not None:
                self.suivis20 += 1
                return np.array((point[0]*(rgb.shape[1]-1), point[1]*(rgb.shape[0]-1)))
        self.replis20 += 1
        return super().locate(rgb, gray)

    def bind_api(self, api, rgb, avatar, evidence):
        api = super().bind_api(api, rgb, avatar, evidence)
        h, w = rgb.shape[:2]
        mouvants = api["moving_objects"]
        legales = tuple(self.cap20.cles.values())

        def objets():
            if self.direct20 is None:
                return tuple(tuple(float(v) for v in o[:6]) for o in mouvants())
            return tuple((x*(w-1), y*(h-1), vx*w, vy*h, aire*w*h, 99. if ttc is None else float(ttc))
                         for _, x, y, vx, vy, aire, _, ttc in self.direct20()[1])

        def menaces():
            return tuple(sorted((o for o in objets() if o[5] < 3.), key=lambda o: o[5]))

        def cibles():
            repos = [o for o in objets() if abs(o[2])+abs(o[3]) < .04*w]
            return tuple(sorted(repos, key=lambda o: (o[0]-avatar[0])**2+(o[1]-avatar[1])**2))

        def vers(point):
            try:
                dx, dy = float(point[0])-float(avatar[0]), float(point[1])-float(avatar[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise SandboxError16("key_toward takes one (x,y) point") from exc
            norme = float(np.hypot(dx, dy))
            if norme < 3.:
                return "wait"
            table = {k: v for k, v in self.controles20.items() if k in legales}
            if not table:
                table = {k: v for k, v in (("ArrowLeft", (-1., 0.)), ("ArrowRight", (1., 0.)), ("ArrowUp", (0., -1.)),
                                           ("ArrowDown", (0., 1.))) if k in legales}
            accords = sorted(((ux*dx+uy*dy)/norme, k) for k, (ux, uy) in table.items())
            if not accords or accords[-1][0] < .3:
                return "wait"
            meilleur, touche = accords[-1]
            for accord, autre in reversed(accords[:-1]):
                ux, uy = table[autre]
                vx, vy = table[touche]
                if accord >= .38 and abs(ux*vx+uy*vy) < .3:
                    return touche+"+"+autre
            return touche

        return {**api, "player": lambda: tuple(float(v) for v in avatar), "objects": objets, "threats": menaces,
                "targets": cibles, "key_toward": vers}


def ancrer20(texte, clusters, couleur, journal):
    """Anchor a Python controller on the cluster whose colour is the tracked avatar's."""
    if couleur is None:
        return texte
    try:
        objet = json.loads(texte)
    except (TypeError, ValueError):
        return texte
    if type(objet) is not dict or objet.get("mode") != "python":
        return texte
    candidats = [(max(abs(a-b) for a, b in zip(c.rgb_median, couleur)), c) for c in clusters if not c.in_hud]
    ecart, proche = min(candidats, key=lambda x: x[0], default=(999, None))
    if proche is None or ecart > 60 or proche.identifiant == objet.get("avatar_id"):
        return texte
    journal.append({"reancre": f"{objet.get('avatar_id')}->{proche.identifiant} suivi", "ms": 0.})
    objet["avatar_id"] = proche.identifiant
    return json.dumps(objet, ensure_ascii=False)


class Architecte20(Architecte19):
    """The Phase 19 architect with the tracker API, the verified controls, a temperature that rises with
    each repair, and the previous controller with its measured outcome when one was withdrawn."""

    def __init__(self, url, opener, **options):
        super().__init__(url, opener, **options)
        self.controles20 = {}
        self.couleur20 = None
        self.revision20 = None
        self.essai20 = 0

    def controller_instructions(self, instruction, cap, ops, geometry):
        texte = super().controller_instructions(instruction, cap, ops, geometry)+API20
        if self.controles20:
            texte += "\nVERIFIED_KEY_EFFECTS: "+json.dumps(self.controles20, separators=(",", ":"))
        if self.revision20:
            r = self.revision20
            texte += (f"\nPREVIOUS CONTROLLER v{r['version']} was withdrawn ({r['raison']}). Measured outcome: "
                      + json.dumps(r["trace"], separators=(",", ":"))+"\nIts source:\n"+r["source"]
                      + "\nWrite an improved controller that fixes this outcome; do not return the same policy.")
        return texte

    def prepare(self, images, clusters, cap, ops, brief, scene, geometry):
        proposer = super().prepare(images, clusters, cap, ops, brief, scene, geometry)
        self.essai20 = 0

        def suivre(diagnostic, precedent):
            return ancrer20(proposer(diagnostic, precedent), clusters, self.couleur20, self.journal)
        return suivre

    def request(self, text, images, limit, schema=None):
        temperature = TEMPERATURES20[min(self.essai20, len(TEMPERATURES20)-1)]
        self.essai20 += 1
        data = {"model": self.modele, "temperature": temperature, "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "text", "text": text}, *images]}]}
        if schema:
            data["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "bounded_controller", "strict": True, "schema": schema}}
        debut = perf_counter()
        entree = {"temperature": temperature}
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


def synthese20(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief, *, positions, controles):
    return synthese16(architect, adjusted, holdout, timeline, pairs, cap, ops, viewport, brief,
                      pilot_factory=partial(Pilot20, cap=cap, positions=positions, controles=controles),
                      compiler=compile_pilot17c, pixels=pixels16b, geometry_pixels=lambda jpeg: pixels15(jpeg, 288),
                      require_pointer=bool(ops), max_ms=VALIDATION17C, sandbox=Sandbox20)


class AgentPhase20(AgentPhase19):
    def etat13b(self):
        super().etat13b()
        self.suivi20 = Suivi20()
        self.progres20 = Progres20()
        self.version20 = 0
        self.revision20 = None
        self.source20 = None
        self.debut_pilote20 = None
        self.reference20 = None
        self.revue20 = 0.
        self.decisions_pilote20 = 0
        self.actions_pilote20 = []
        self.sondes20 = 0
        self.file_sonde20 = []
        self.repos_sonde20 = False
        self.decisions20 = []                       # A/B verdicts of this game
        self.derniere_observation20 = None
        self.bloque_depuis20 = None
        self.refutation20 = None                    # (start, onsets before) while a blocked verdict is tested
        self.derniere_refutation20 = -99.
        self.refute_jusqua20 = -99.

    def _init13b(self, obs, tools):
        """Legal keys are read from the brief by fixed patterns; a wording they miss must not cripple the agent."""
        super()._init13b(obs, tools)
        controles = str(obs.info.get("controls", ""))
        complet = completer_controles20(controles, self.cap.cles.values())
        if complet != controles:
            avant = set(self.cap.cles.values())
            super()._init13b(SimpleNamespace(info={**obs.info, "controls": complet}), tools)
            self.statistiques["touches_ajoutees20"] += len(set(self.cap.cles.values())-avant)

    # ------------------------------------------------------------------ perception

    def _touches20(self, obs):
        """Keys active from this observation on: those held, and a tap our previous reply just played."""
        touches = list((obs.held or {}).get("keys") or ())
        precedente = self.derniere_action10
        if precedente is not None:
            if precedente.tool == "press_key" and precedente.params.get("key"):
                touches.append(precedente.params["key"])
            elif precedente.tool == "sequence":
                etapes = precedente.params.get("steps") or ()
                touches += [k for k in (etapes[0].get("keys") or ())] if etapes else []
        return list(dict.fromkeys(str(k) for k in touches))

    def _direction20(self, touches):
        """Screen direction of the held keys: measured on the avatar when known, nominal otherwise."""
        table = self.suivi20.table
        connus = [table[k] for k in touches if k in table]
        if not connus:
            return direction16(touches)
        x, y = sum(v[0] for v in connus), sum(v[1] for v in connus)
        norme = float(np.hypot(x, y))
        return (x/norme, y/norme) if norme > 1e-6 else None

    def _observer19(self, obs, t, delta):
        self.derniere_observation20 = obs
        touches = self._touches20(obs)
        en_jeu = self._jeu19() or self.refutation20 is not None
        if en_jeu and self.cadre18 is not None:
            self.suivi20.touche(t, touches)
            self.suivi20.observer(self.cadre18, t)
            self.progres20.observer(grille20(self.cadre18), t)
            self.statistiques["ticks_jeu20"] += 1
            self.statistiques["suivi_avatar20"] += self.suivi20.position() is not None
        avant = len(self.rejeu19.observations)
        super()._observer19(obs, t, delta)
        if self.suivi20.table and len(self.rejeu19.observations) and (
                len(self.rejeu19.observations) != avant or avant == self.rejeu19.observations.maxlen):
            # Controllers are fitted on measured key effects, so remapped controls stay causal.
            dernier = self.rejeu19.observations[-1]
            if dernier[0] == t:
                self.rejeu19.observations[-1] = (dernier[0], dernier[1], self._direction20(touches))

    def _texte18(self, obs, t):
        stable, dyn = super()._texte18(obs, t)
        if ligne := texte_controles20(self.suivi20.controles()):
            dyn += "\n"+ligne
            self.statistiques["controles_dans_prompt20"] += 1
        return stable, dyn

    # ------------------------------------------------------------------ control probing

    def _departs20(self):
        return sum(sum(c.debuts.values()) for c in self.suivi20.corps.values())

    def _etat19(self, t):
        if t < self.refute_jusqua20 and self.etat_semantique in {"MENU", "GAME_OVER"}:
            # Keys just moved a body on this screen: it is play, whatever the screen was read as.
            self.etat_semantique = "PLAYING"
            self.statistiques["verdicts_refutes20"] += 1
        super()._etat19(t)
        if self.etat_semantique in {"MENU", "GAME_OVER"}:
            self.bloque_depuis20 = t if self.bloque_depuis20 is None else self.bloque_depuis20
        else:
            self.bloque_depuis20 = None

    def _sonder20(self, obs, t, largeur, hauteur):
        """Hold each legal direction key briefly, with a rest between two keys. In play, until the tracker has
        measured what every direction key does. On a screen read as a menu or a game over for several seconds,
        once in a while, to test that verdict: if a body starts moving under the keys, the screen is play."""
        connues = self.suivi20.controles()
        legales = set(self.cap.cles.values()) if self.cap is not None else set()
        directions = [k for k in DIRECTIONS20 if k in legales][:4]
        restantes = [k for k in directions if k not in connues]
        bloque = self.etat_semantique in {"MENU", "GAME_OVER"}
        if self.refutation20 is not None and not self.file_sonde20 and not self.repos_sonde20:
            debut, avant = self.refutation20
            self.refutation20 = None
            if self._departs20() >= avant+2:
                self.refute_jusqua20 = t+REFUTE20
                self.etat_semantique = "PLAYING"
                self.statistiques["refutations20"] += 1
            return None
        if bloque and self.refutation20 is None:
            if (self.bloque_depuis20 is None or t-self.bloque_depuis20 < REFUTATION20 or not directions
                    or t-self.derniere_refutation20 < REFUTATION_ECART20):
                return None
            self.refutation20, self.derniere_refutation20 = (t, self._departs20()), t
            self.file_sonde20, self.repos_sonde20 = list(directions), False
            self.statistiques["tests_verdict20"] += 1
        elif self.refutation20 is None:
            if (self.etat_semantique != "PLAYING" or not restantes or t-self.debut_vie19 < SONDE_DEBUT20
                    or self.suivi20.camera):
                self.file_sonde20, self.repos_sonde20 = [], False
                return None
        if self.repos_sonde20:
            # A rest with every input released: the next key then starts from a body at rest.
            self.repos_sonde20 = False
            repos = compiler18(["wait"], self.cap, self.ops12, largeur, hauteur, horizon=SONDE_REPOS_MS20)
            return None if repos is None else Action(repos.tool, repos.params, {"phase": "sonde20_repos"})
        if not self.file_sonde20:
            if self.sondes20 >= SONDES20:
                return None
            self.file_sonde20 = list(restantes)
            self.sondes20 += 1
        touche = self.file_sonde20.pop(0)
        if self.refutation20 is None and touche in connues:
            return None
        sonde = compiler18([touche], self.cap, self.ops12, largeur, hauteur, horizon=SONDE_MS20)
        if sonde is None:
            return None
        self.repos_sonde20 = True
        self.statistiques["sondes20"] += 1
        return Action(sonde.tool, sonde.params, {"phase": "sonde20"})

    # ------------------------------------------------------------------ synthesis with the tracker

    def _architecte19(self):
        if self.fabrique_architecte19 is not None:
            return self.fabrique_architecte19()
        if not hasattr(self.vlm, "opener"):
            return None
        return Architecte20(self.vlm.url, self.vlm.opener)

    def _lancer19(self, obs, t, largeur, hauteur):
        if (self.pilote19 is not None or self.futur19 is not None or self.coach_pool is None or not self._jeu19()
                or self.coach_venir is not None or len(self.rejeu19.observations) < OBSERVATIONS20
                or t-self.dernier_synth19 < ECART_SYNTHESE20 or t < self.bloque19 or self.syntheses19 >= SYNTHESES20
                or self.file_sonde20 or self.repos_sonde20):
            return
        architecte = self._architecte19()
        if architecte is None:
            return
        brief = str(obs.info.get("description", ""))+"\n"+str(obs.info.get("controls", ""))
        if self.playbook:
            brief += "\nLive tactical feedback: "+self.playbook[:220]
        rejeu, self.rejeu19 = self.rejeu19, Capture17C()
        positions = {}
        for instant, _, _ in rejeu.observations:
            if (point := self.suivi20.position_a(instant, .05)) is not None:
                positions[instant] = point
        controles = {k: (round(v[0], 2), round(v[1], 2)) for k, v in self.suivi20.table.items()}
        corps = self.suivi20.corps.get(self.suivi20.avatar)
        architecte.controles20 = {k: nom_direction20(*v) for k, v in controles.items()}
        architecte.couleur20 = corps.couleur if corps is not None else None
        architecte.revision20, self.revision20 = self.revision20, None
        self.syntheses19 += 1
        self.dernier_synth19 = t
        self.statistiques["syntheses19"] += 1
        self.statistiques["revisions20"] += architecte.revision20 is not None
        self.statistiques["positions_suivies20"] += len(positions)
        self.futur19 = (self.index_partie, self.coach_pool.submit(
            self._ecrire20, architecte, rejeu, self.cap, dict(self.ops12), (largeur, hauteur), brief, positions,
            controles))

    @staticmethod
    def _ecrire20(architecte, rejeu, cap, ops, viewport, brief, positions, controles):
        lag = lag17c(rejeu)
        echantillon = rejeu.preparer(lag)
        if echantillon is None:
            return None, [], 0., lag, []
        table = {empreinte20(pixels16b(jpeg)): positions[instant]
                 for instant, jpeg, _ in rejeu.observations if instant in positions}
        pilote, essais, ms = synthese20(architecte, *echantillon, cap, ops, viewport, brief, positions=table,
                                        controles=controles)
        return pilote, essais, ms, lag, list(getattr(architecte, "journal", ()))

    def _recevoir19(self, t):
        avant = self.pilote19
        super()._recevoir19(t)
        pilote = self.pilote19
        if pilote is None or pilote is avant:
            return
        if isinstance(pilote, Pilot20):
            pilote.direct20 = lambda: (self.suivi20.position(), self.suivi20.objets())
        self.version20 += 1
        self.debut_pilote20, self.revue20 = t, t+FENETRE_AB20
        self.decisions_pilote20, self.actions_pilote20 = 0, []
        # The actor's progress rate just before the controller took over is the reference of the comparison.
        debut = max(self.debut_vie19, t-FENETRE_AB20)
        self.reference20 = self.progres20.taux(debut, t) if t-debut >= .5*FENETRE_AB20 else None
        profil = pilote.profile
        self.source20 = profil[1].source if isinstance(profil, tuple) and hasattr(profil[1], "source") else None

    # ------------------------------------------------------------------ A/B on progress and rewrite

    def _trace20(self, t, raison):
        debut = self.debut_pilote20 if self.debut_pilote20 is not None else t
        actions = self.actions_pilote20[-60:]
        frequente = max((actions.count(a) for a in set(actions)), default=0)
        pilote = self.pilote19
        vus = getattr(pilote, "suivis20", 0)
        total = vus+getattr(pilote, "replis20", 0)
        return {"played_s": round(t-debut, 1), "decisions": self.decisions_pilote20,
                "progress_per_min_controller": round(self.progres20.taux(debut, t), 2) if t > debut else 0.,
                "progress_per_min_actor": None if self.reference20 is None else round(self.reference20, 2),
                "actor_median_life_s": round(median(self.vies_acteur19), 1) if self.vies_acteur19 else None,
                "most_repeated_action_share": round(frequente/len(actions), 2) if actions else None,
                "avatar_tracked_share": round(vus/total, 2) if total else None, "reason": raison[:60]}

    def _retirer20(self, t, raison):
        """Keep what the rewrite needs before the controller is dropped."""
        if self.pilote19 is not None and self.source20:
            self.revision20 = {"version": self.version20, "raison": raison[:60], "source": self.source20[:900],
                               "trace": self._trace20(t, raison)}
        self.debut_pilote20 = None

    def _rendre19(self, obs, raison):
        self._retirer20(float(obs.elapsed_s), raison)
        return super()._rendre19(obs, raison)

    def _fin_vie19(self, t):
        pilote = self.pilote19
        super()._fin_vie19(t)
        if pilote is not None and self.pilote19 is None:
            self.pilote19 = pilote
            self._retirer20(t, self.raisons19[-1] if self.raisons19 else "mort_precoce")
            self.pilote19 = None

    def _comparer20(self, obs, t):
        """The controller keeps the game only while it progresses at least as well as the actor did."""
        if self.pilote19 is None or self.debut_pilote20 is None or t < self.revue20:
            return None
        self.revue20 = t+REVUE_AB20
        fenetre = min(t-self.debut_pilote20, 1.5*FENETRE_AB20)
        taux = self.progres20.taux(t-fenetre, t)
        reference = self.reference20
        verdict = {"t": round(t, 1), "version": self.version20, "controleur": round(taux, 2),
                   "acteur": None if reference is None else round(reference, 2)}
        raison = None
        if reference is not None and reference >= PLANCHER_AB20 and taux < RAPPORT_AB20*reference:
            raison = f"battu {taux:.1f}<{reference:.1f}/min"
        elif t-self.debut_pilote20 >= STAGNATION20 and self.progres20.taux(t-STAGNATION20, t) == 0.:
            raison = f"sans_progres {STAGNATION20:.0f}s"
        verdict["verdict"] = raison or "garde"
        self.decisions20.append(verdict)
        if raison is None:
            self.statistiques["gardes20"] += 1
            return None
        self.statistiques["battus20"] += 1
        self.bloque19 = t+BLOCAGE_AB20
        return self._rendre19(obs, raison) or Action("skip", {}, {"phase": "rendu20"})

    def _piloter19(self, obs, t, largeur, hauteur, delta):
        if (retrait := self._comparer20(obs, t)) is not None:
            return retrait
        action = super()._piloter19(obs, t, largeur, hauteur, delta)
        if action is not None and action.meta.get("phase", "").startswith("pilote19"):
            self.decisions_pilote20 += 1
            self.actions_pilote20.append(json.dumps([action.tool, action.params], sort_keys=True)[:120])
            del self.actions_pilote20[:-120]
            return action
        if action is None and self.pilote19 is None:
            return self._sonder20(obs, t, largeur, hauteur)
        return action

    def bilan19(self):
        bilan = super().bilan19()
        bilan["phase20"] = {"suivi": self.suivi20.bilan(), "version": self.version20, "sondes": self.sondes20,
                            "decisions_ab": list(self.decisions20[-12:]),
                            "revision_en_attente": self.revision20 is not None}
        return bilan
