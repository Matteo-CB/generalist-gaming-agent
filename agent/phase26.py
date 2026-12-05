"""Phase 26A: measured facts, an append-only prompt and servo verbs around one fast actor.

Every frame of an observation goes through the deterministic lane of vision26; the HUD is read off the loop by
hud_ocr26; controle26 names the player, proves its keys and plays the verbs at the frame rate. The model is
asked one short line. Its prompt is laid out so that everything before the last picture is a byte-stable
prefix: the frozen system text and brief, a header with the mode and the frozen playbook, a text log that only
grows (and is drained by blocks), then the measured facts of this turn and the single picture NOW.
Nothing here knows a game.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import re
import threading
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import replace
from statistics import median
from time import perf_counter
from urllib.parse import urlparse
from urllib.request import Request

from PIL import Image
from gga.protocol import Action

from agent.phase21 import MODELE21, URL21, Ecran21, Op21, compiler21, ecrire21, touche21
from agent.memoire25 import Memoire25, champs25, reponse_finale25
from agent.vision26 import (AGE_STABLE26, SIM_DT26, Vision26, decoder26, surimprimer26, vue26)
from agent.hud_ocr26 import Hud26
from agent.controle26 import (AXES26, EFFET26, IMAGES26, Causal26, Chronologie26, KeyState26, Ordre26, Pilote26,
                              Rotation26, Sondes26, lire26)


ACTEUR26 = (
    "You play a browser game in real time from one screenshot per turn. The game keeps running while you answer: "
    "reply at once with ONE short line of commands and nothing else. Maximize the score through the mechanics "
    "the GOAL names. MEASURED lines are facts read off the screen by code, with positions on a 0-999 grid "
    "(x to the right, y down); the PLAYBOOK is the coach's guess and may be wrong. On a title, menu or "
    "game-over screen, start or restart with the visible button or the key the CONTROLS name. When the LOG "
    "shows that a command had NO EFFECT, do something else."
)
CLAVIER26 = "Commands: tap KEY [N]; hold KEY[+KEY] [MS]; wait MS"
SOURIS26 = ("; click X Y; rclick X Y; clicks X Y N; drag X Y X2 Y2; scroll X Y DY; aim X Y (moves only the "
            "mouse). hold KEY+Mouse X Y [MS] moves and fires together")
USAGE26 = (". Separate up to three commands with ';'. A final hold without MS lasts until your next reply: "
           "use it for continuous movement. In grid or turn-based games one tap is one move: answer 1 to 5 taps.")
VERBES26 = ("Servo verbs, steered by code 20 times per second (prefer them when they fit): TO E7 walks YOU to "
            "entity E7 and follows it; AVOID dodges what moves toward YOU; GOTO X Y walks YOU to a point")
VERBES_SOURIS26 = ("; AIM E7 keeps the mouse on E7 and holds fire; CLICK #3 clicks mark [3]. One movement verb "
                   "and one pointer verb may be combined: AIM E4; AVOID")
VERBES_FIN26 = (". A verb runs until you send another command or its target is gone. Verbs that move YOU need "
                "the MEASURED line YOU; while it says unknown, use hold or tap.")
MARQUES26 = "Marks [1], [2]... on the picture are clickable candidates; MEASURED lists their positions."
STRATEGE26 = (
    "You coach a player of a browser game. Read the picture and the MEASURED facts (read off the screen by "
    "code) and find the earliest prerequisite that actually blocks progress. Compare THEN and NOW when both "
    "are given. After thinking, answer with one line per field, in this order: STATE, HUD, PHASE, PLAN, then "
    "optional TEST, SCORING, NEVER_DO. STATE is menu, playing or over. HUD quotes only readable values; "
    "write score=N only if visible. PHASE is one immediate verifiable prerequisite and goal. PLAN is the next "
    "executable step and how to verify it, within 260 characters. SCORING is the observed scoring mechanic. "
    "NEVER_DO is a confirmed harmful action. TEST is one short command of at most 800 ms followed by => and "
    "the expected result, or none. Write concise finished sentences and omit uncertain fields."
)
POINTEUR26 = re.compile(r"\b(?:mouse|cursor|pointer|click|drag|aim|scroll|touchscreen)\b", re.I)
TOUCHE_BRIEF26 = re.compile(r"\b(?:Arrow(?:Up|Down|Left|Right)|WASD|arrows?|[wasd])\b", re.I)
FIN26 = (frozenset({"game", "over"}), frozenset({"retry"}), frozenset({"restart"}), frozenset({"try", "again"}),
         frozenset({"play", "again"}), frozenset({"press", "start"}), frozenset({"click", "start"}))
BLOC_VIF26, BLOC_CALME26 = 6, 12     # turns of the log drained at once in real time / in a calm game
PLAYBOOK_S26 = 15.                   # seconds between two versions of the playbook shown to the actor
REPOS26 = .8                         # seconds after an input before what still moves is moving by itself
SUITE26 = 8                          # decisions of unbroken motion no step's animation lasts (1.6 s)
PERIME_TTC26, PERIME_S26 = .8, .65   # a reply older than 0.65 s is dropped when a contact is under 0.8 s away
JETONS_MACRO26, JETONS_BRUT26 = 24, 48


def texte26(texte):
    return {"type": "text", "text": texte}


def image26(image, *, fluide):
    """JPEG q88 for flowing action, PNG for text, pixel art and grids."""
    tampon = io.BytesIO()
    if fluide:
        image.save(tampon, "JPEG", quality=88)
        mime = "jpeg"
    else:
        image.save(tampon, "PNG", compress_level=1)
        mime = "png"
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,"
                                                      + base64.b64encode(tampon.getvalue()).decode("ascii")}}


def prefixe26(messages):
    """The bytes of a request that come before its turn-specific part: what a prefix cache can keep."""
    systeme = messages[0]["content"]
    corps = messages[1]["content"][0]["text"]
    return (systeme+"\x00"+corps[:corps.index("MODE: ")]).encode()


class Connexion26:
    """A keep-alive connection per thread to the local server, opened once and reused."""

    def __init__(self):
        self.local = threading.local()

    def __call__(self, requete, timeout):
        url = urlparse(requete.full_url)
        for essai in (0, 1):
            connexion = getattr(self.local, "connexion", None)
            if connexion is None:
                connexion = self.local.connexion = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
            try:
                connexion.timeout = timeout
                if connexion.sock is not None:
                    connexion.sock.settimeout(timeout)
                connexion.request("POST", url.path, body=requete.data,
                                  headers={**dict(requete.header_items()), "Connection": "keep-alive"})
                reponse = connexion.getresponse()
                return Reponse26(reponse.status, reponse.read())
            except (http.client.HTTPException, ConnectionError, BrokenPipeError):
                connexion.close()
                self.local.connexion = None
                if essai:
                    raise
        raise ConnectionError("unreachable")


class Reponse26:
    def __init__(self, status, corps):
        self.status, self.corps = status, corps

    def read(self):
        return self.corps

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Client26:
    def __init__(self, *, url=URL21, modele=MODELE21, ouvrir=None):
        self.url, self.modele, self.ouvrir = url, modele, ouvrir or Connexion26()

    def demander(self, messages, role, t, *, jetons, reflexion=0, ligne=False):
        """(final text, truncated?, (prompt tokens, cached tokens)) of one request. No schema: the drafter
        runs at full speed. `ligne` stops the reply at its first line."""
        data = {"model": self.modele, "messages": messages, "max_tokens": int(jetons), "temperature": 0.0,
                "top_p": 1.0, "top_k": 1, "skip_special_tokens": True,
                "chat_template_kwargs": {"enable_thinking": bool(reflexion)}}
        if reflexion:
            data["custom_params"] = {"thinking_budget": int(reflexion)}
        if ligne:
            data["stop"] = ["\n"]
        entetes = {"Content-Type": "application/json", "X-GGA-Phase22-Role": role, "X-GGA-Observation-Time": str(t)}
        requete = Request(self.url, data=json.dumps(data).encode(), headers=entetes)
        with self.ouvrir(requete, timeout=16. if reflexion else 5.) as reponse:
            corps = json.loads(reponse.read())
        choix = corps["choices"][0]
        usage = corps.get("usage") or {}
        garde = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return (reponse_finale25(choix["message"]), choix.get("finish_reason") == "length",
                (usage.get("prompt_tokens"), garde))


class Requete26:
    """One request in flight per slot. A worker never writes the agent's state: its result is read by step(),
    which checks the episode it was sent for."""

    def __init__(self):
        self.fil = self.future = self.contexte = None

    def lancer(self, contexte, appel, *args, **kwargs):
        self.contexte = contexte
        future = self.future = Future()

        def travail():
            debut = perf_counter()
            try:
                reponse = appel(*args, **kwargs)
            except Exception:
                reponse = None
            future.set_result((reponse, (perf_counter()-debut)*1000))

        self.fil = threading.Thread(target=travail, daemon=True)
        self.fil.start()

    def prendre(self):
        if self.future is None or not self.future.done():
            return None
        resultat = self.contexte, *self.future.result()
        self.future = self.contexte = None
        return resultat

    def oublier(self):
        self.future = self.contexte = None


def duree26(ops):
    return sum(op.ms if op.ms is not None else
               150*op.n if op.nom == "appui" else 100*op.n if op.nom == "clics" else
               150 if op.nom == "clic" else 800 for op in ops)


def continuites26(ops):
    """A program whose direction is not dropped by a tap: run and jump, strafe and dash.

    "hold Right; tap Space; hold Right" keeps Right down while Space is pressed; a program that ends with a
    tap after an open directional hold, or with a short timed hold of a direction held before, goes on
    holding that direction until the next reply. Returns (program, taps bridged)."""
    def directions(op):
        return set(op.touches) & AXES26.keys() if op.nom == "tenir" else set()

    programme, ponts = list(ops), 0
    for i in range(1, len(ops)-1):
        avant, tap, apres = ops[i-1:i+2]
        if (directions(avant) and avant.touches == apres.touches and apres.nom == "tenir"
                and avant.boutons == apres.boutons and tap.nom == "appui" and tap.n == 1
                and not set(tap.touches) & set(avant.touches)):
            programme[i] = replace(avant, touches=tuple(dict.fromkeys((*avant.touches, *tap.touches))), xy=None, ms=100)
            ponts += 1
    if len(ops) >= 2:
        maintien, fin = ops[-2], ops[-1]
        if (maintien.nom == "tenir" and maintien.ms is None and directions(maintien) and fin.nom == "appui"
                and fin.n == 1 and not set(fin.touches) & set(maintien.touches)):
            programme = [*programme[:-1], replace(maintien, touches=tuple(dict.fromkeys(
                (*maintien.touches, *fin.touches))), xy=None, ms=100), replace(maintien, xy=None)]
            ponts += 1
        elif (directions(fin) and len(directions(fin)) == len(fin.touches) and fin.ms is not None
              and 50 <= fin.ms <= 400 and any(directions(o) == directions(fin) and o.boutons == fin.boutons
                                              for o in ops[:-1])):
            programme.append(replace(fin, ms=None, xy=None))
    return programme, ponts


def taps26(ops):
    """The direction keys of a reply made only of taps, one entry per press; None otherwise."""
    touches = []
    for op in ops:
        if op.nom != "appui" or op.touches[0] not in AXES26:
            return None
        touches.extend([op.touches[0]]*op.n)
    return touches[:5] or None


class AgentPhase26:
    def __init__(self, client=None, *, macros26=True):
        self.client = client or Client26()
        self.macros26 = bool(macros26)
        self.job, self.coach, self.amorce = Requete26(), Requete26(), Requete26()
        self.index_partie = 0
        self.episode_uid = 0
        self.statistiques = Counter()
        self.dernier_t = None
        self.erreurs = deque(maxlen=12)
        self.lecteur = None
        self.vision = self.hud = None
        self.causes_episode = Counter()
        self.cpu_ms = []

    # ---- episodes ----
    def reset_episode(self, info, image):
        """Everything of the previous game is dropped at once; late answers are told apart by episode_uid."""
        self.episode_uid += 1
        self.index_partie += 1
        self.job.oublier()
        self.coach.oublier()
        largeur, hauteur = info.get("width"), info.get("height")
        if not largeur or not hauteur:
            with Image.open(io.BytesIO(image)) as entete:
                largeur, hauteur = entete.size
        self.largeur, self.hauteur = int(largeur), int(hauteur)
        if self.hud is not None:
            self.lecteur = self.hud.lecteur or self.lecteur
        self.vision = Vision26(self.largeur, self.hauteur)
        self.hud = Hud26(self.vision.mapper, self.lecteur)
        self.chrono = Chronologie26()
        self.causal = Causal26(self.vision.mapper.reduction, self.chrono)
        self.rotation = Rotation26()
        self.pilote = Pilote26(self.vision, self.causal, self.vision.mapper)
        self.memoire = Memoire25()
        self.causes_episode = Counter()
        self.cpu_ms = []
        self.epoque = 0
        self.etat, self.ecran_menu = "menu", None
        self.journal, self.derniere_ligne = [], ""
        self.playbook, self.playbook_t, self.playbook_attente = "No verified strategy yet.", -100., None
        self.entree = None                       # the command being played: what the log will say of it
        self.evenements = deque(maxlen=4)        # (t, text) of what the HUD just did
        self.reseau = None                       # raw commands received, waiting for their moment
        self.file = deque()                      # verified steps of a route in a calm game
        self.attente_pas = None
        self.maintien = None
        self.point = None
        self.t_envoi, self.dernier_ops = -10., []
        self.latences = deque(maxlen=16)
        self.p75 = .28
        self.frame_vue = None
        self.autonome_jusque = self.continu_jusque = -1.
        self.tenue_mobile = self.repos_mobile = self.suite_mobile = 0
        self.fin_absents = Counter()             # words of an end -> reads made in play that did not show them
        self.fin_ignores = set()                 # words of an end under which play went on: a help line
        self.fin_cause, self.fin_lecture_t, self.retour_t = None, -10., 0.
        self.gain_t = self.vie_t = self.nouveau_t = 0.
        self.nouveaute_t = -10.
        self.coach_t, self.prochain_blocage = -50., 22.
        self.vues_coach, self.vue_coach_t = deque(maxlen=24), -10.
        self.autopsie, self.fin_vie = (), False
        self.images = deque(maxlen=10)           # (t, raw frame) of the last two seconds, for an autopsy
        self.mortes, self.inventaire = set(), ()
        self.marques = {}
        self.clics_morts = deque(maxlen=4)
        self.murs_ecran = {}
        self.cellules_depuis = 0
        self.avatar_t = None
        self.jeu_t = None
        self.lance_t = -10.
        self.repete = 0
        self.amorce.oublier()
        self.amorce_texte, self.amorce_tete, self.amorce_t = "\x00", "", -10.
        self.amorce_variante, self.amorce_mesuree, self.cache_vu = 0, False, None
        self.jetons_vus = [0, 0]
        self.images_vues = 0
        self.hud_lu = False
        self._configurer(info)

    def _configurer(self, info):
        controles = " ".join(str(info.get("controls") or "").split())[:1100]
        objectif = " ".join(str(info.get("description") or "").split())[:1100]
        self.avec_souris = bool(POINTEUR26.search(controles))
        touches = {touche21(k[0]) for k in TOUCHE_BRIEF26.finditer(controles)}
        if re.search(r"\b(?:arrows?|arrow keys)\b", controles, re.I):
            touches.update(k for k in AXES26 if k.startswith("Arrow"))
        if re.search(r"\bWASD\b", controles, re.I):
            touches.update("wasd")
        self.directions = tuple(k for k in AXES26 if k in touches) or tuple(k for k in AXES26 if k.startswith("Arrow"))
        brief = f"GOAL: {objectif}\nCONTROLS: {controles}"
        commandes = CLAVIER26+(SOURIS26 if self.avec_souris else "")+USAGE26
        macros = VERBES26+(VERBES_SOURIS26 if self.avec_souris else "")+VERBES_FIN26
        self.fixe = "\n".join(filter(None, (ACTEUR26, commandes, macros if self.macros26 else "",
                                            MARQUES26 if self.avec_souris else "", brief)))
        self.fixe_stratege = "\n".join((STRATEGE26, commandes, brief))
        self.sondes = Sondes26(controles, self.directions, self.avec_souris)

    def _compter(self, champ, n=1):
        if n:
            self.causes_episode[champ] += n
            self.statistiques[champ] += n

    # ---- state ----
    def _temps_reel(self, t):
        return self.etat == "playing" and t <= max(self.autonome_jusque, self.continu_jusque)

    def _changer(self, etat, t):
        if etat == self.etat:
            return False
        if etat == "over" and not self.fin_vie:
            self.fin_vie = True
            self.autopsie = tuple(min(self.images, key=lambda x: abs(t-x[0]-age))[1] for age in (1.6, .8, .2)
                                  if self.images)
            self._compter("morts")
        elif etat == "playing":
            self.fin_vie = False
            self.retour_t = t
            if self.jeu_t is None:
                self.jeu_t = t
        self.etat = etat
        self.ecran_menu = None if etat == "playing" or self.vision.rgb is None else Ecran21(
            Image.fromarray(self.vision.rgb))
        if etat != "playing":                                # the player is to be found again, its keys are kept
            self.causal.purger()
            self.vision.avatar = None
        self.epoque += 1
        self.reseau = None
        self.file.clear()
        self.attente_pas = None
        self.clics_morts.clear()
        self._compter("changements_etat")
        return True

    def _purger_espace(self):
        """A reload, a relaunch or a new screen: places are void, rules stay."""
        self.vision.purger()
        self.causal.purger()
        self.pilote.finir("screen changed")
        self.file.clear()
        self.attente_pas = None
        self.murs_ecran = {}
        self.epoque += 1
        self.reseau = None

    # ---- the log ----
    def _ouvrir(self, commande, t, genre):
        self._clore(t)
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        self.entree = {"cmd": commande, "t": t, "genre": genre, "cellules": 0, "evenements": [],
                       "depart": self.vision.mapper.analyse_vers_grille(avatar.x, avatar.y) if avatar else None,
                       "pousse": False}
        self.cellules_depuis = 0

    def _clore(self, t, raison=""):
        """The command that just ended becomes one line of the log, with what was measured of it."""
        e, self.entree = self.entree, None
        if e is None:
            return
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        parties = list(dict.fromkeys(e["evenements"]))
        if raison:
            parties.append(raison)
        if e["depart"] is not None and avatar is not None and e["genre"] != "menu":
            x, y = self.vision.mapper.analyse_vers_grille(avatar.x, avatar.y)
            dx, dy = x-e["depart"][0], y-e["depart"][1]
            parties.append(f"YOU moved {dx:+d},{dy:+d}" if abs(dx)+abs(dy) >= 6 else "YOU did not move")
        elif e["cellules"] == 0:
            parties.append("NO EFFECT")
        elif e["cellules"] > 250:
            parties.append("NEW SCREEN")
        elif not parties:
            parties.append("screen changed")
        ligne = f"{e['cmd'][:70]} -> {'; '.join(parties)[:90]}\n"
        if ligne == self.derniere_ligne:
            self.repete += 1
            return
        self.repete = 0
        self.derniere_ligne = ligne
        self.journal.append(ligne)
        bloc = BLOC_VIF26 if self._temps_reel(t) else BLOC_CALME26
        if len(self.journal) > 2*bloc:                       # drained by blocks: the prefix changes rarely
            del self.journal[:bloc]
            self._compter("journal_draines")

    # ---- prompts ----
    def _mode_image(self, t):
        """(overlay, long side, fluid?) of the picture the actor gets: one exclusive visual budget."""
        if self.etat != "playing":
            return ("ui" if self.avec_souris else "clean"), 768, False
        if self._temps_reel(t):
            return "realtime", (768 if self.avec_souris else 576), True
        if self.avec_souris and self.causal.avatar is None:
            return "ui", 768, False
        return "clean", 1024, False

    def _faits(self, t, marques):
        """MEASURED NOW: what code read off this frame. No guess goes here."""
        lignes = [f"STATE: {self.etat}"]
        hud = self.hud.texte()
        if hud:
            lignes.append("HUD: "+hud)
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        if self.etat == "playing":
            if avatar is not None:
                x, y = self.vision.mapper.analyse_vers_grille(avatar.x, avatar.y)
                extra = " (falls: gravity)" if self.vision.gravite.g else ""
                extra += " (turns and thrusts)" if self.causal.rotation else ""
                lignes.append(f"YOU: E{avatar.id} at {x},{y}{extra}")
            else:
                lignes.append("YOU: unknown (press and release different direction keys: code finds YOU by "
                              "what the keys move)")
            for p in self.vision.entites(garder=self._cibles()):
                if avatar is None or p.id != avatar.id:
                    lignes.append(self.vision.decrire(p))
            if avatar is not None:
                murs = self.pilote.grille.bloquees(avatar.x, avatar.y, self.directions)
            else:
                murs = sorted(self.murs_ecran.get(self._signature(), ()))
            if murs:
                lignes.append("BLOCKED here: "+", ".join(murs))
            cles = self.causal.texte()
            if cles:
                lignes.append("KEYS: "+cles+" (already translated: name the direction you want)")
        if marques:
            textes = {}
            for boite, texte in self.hud.textes:
                gx, gy = self.vision.mapper.natif_vers_grille((boite[0]+boite[2])/2, (boite[1]+boite[3])/2)
                textes[(gx, gy)] = texte
            parties = []
            for k, ((x, y), _) in sorted(marques.items()):
                proche = min(textes, key=lambda p: abs(p[0]-x)+abs(p[1]-y), default=None)
                nom = f" '{textes[proche][:18]}'" if proche and abs(proche[0]-x)+abs(proche[1]-y) <= 40 else ""
                parties.append(f"[{k}] {x},{y}{nom}")
            lignes.append("MARKS: "+"; ".join(parties))
        if self.clics_morts:
            lignes.append("Clicks with NO EFFECT: "+", ".join(f"{x},{y}" for x, y in self.clics_morts))
        recents = [f"{texte} {t-quand:.1f}s ago" for quand, texte in self.evenements if t-quand <= 4.]
        if recents:
            lignes.append("EVENTS: "+"; ".join(recents))
        if self.pilote.actif:
            lignes.append(f"IN_FLIGHT: {self.pilote.ordre.texte} for {t-self.pilote.depuis:.1f}s")
        elif self.entree is not None and t-self.entree["t"] < 1.5:
            lignes.append(f"IN_FLIGHT: {self.entree['cmd'][:60]}")
        if self.pilote.raison and not self.pilote.actif:
            lignes.append("LAST VERB ENDED: "+self.pilote.raison)
        if self.repete >= 3:
            lignes.append(f"The last command was repeated {self.repete+1} times with the same result: change it.")
        return lignes

    def _cibles(self):
        """Tracks a running verb names: they stay listed and tagged whatever else is on screen."""
        ordre = self.pilote.ordre
        if ordre is None:
            return ()
        return tuple(x[1] for x in (ordre.mouvement, ordre.pointeur) if x and x[0] in ("to", "aim"))

    def _signature(self):
        petit = self.vision.gris[::10, ::10] >> 4
        return hashlib.md5(petit.tobytes()).hexdigest()[:10]

    def _entete(self, t):
        if self.playbook_attente is not None and t-self.playbook_t >= PLAYBOOK_S26:
            self.playbook, self.playbook_t, self.playbook_attente = self.playbook_attente, t, None
        playbook = self.playbook
        if self.hud_lu:                                      # the HUD is measured: the coach's old reading goes
            playbook = "\n".join(l for l in playbook.splitlines() if not l.startswith("HUD:")) or playbook
        return f"PLAYBOOK (the coach's guesses):\n{playbook}\nLOG (oldest first):\n"+"".join(self.journal)

    def _tete(self):
        """First lines of the turn's own part: they open every request of this mode and state."""
        return f"MODE: {'PLAY' if self.etat == 'playing' else 'MENU'}\nMEASURED NOW:\nSTATE: {self.etat}\n"

    def _amorcer(self, t):
        """Keep one resume point of the engine on the stable prefix.

        The engine resumes a prompt only from a point it saved: the end of an earlier request. A request
        made of the prefix alone, one token long, saves that point; the actor's requests then start from it.
        It is sent again when the prefix changed (a new playbook, a drained log) or grew by a few lines."""
        fini = self.amorce.prendre()
        if fini is not None and fini[1] is None:
            self._compter("amorces_erreurs")
        if self.amorce.future is not None or self.coach.future is not None or t-self.amorce_t < 3.:
            return
        prefixe = self._entete(t)
        mesure = self.cache_vu                               # (prompt, cached) tokens of the last actor reply
        attendu = (len(self.fixe)+len(self.amorce_texte))/4.6
        rate = (mesure is not None and mesure[1] is not None and mesure[1] < .7*attendu
                and t-self.amorce_t >= 6. and self.amorce_mesuree)
        if prefixe.startswith(self.amorce_texte) and len(prefixe)-len(self.amorce_texte) < 960 and not rate \
                and self.amorce_tete == self._tete():
            return
        if rate:                                             # the point fell in the request's tail: move it
            self.amorce_variante ^= 1
            self._compter("amorces_decalees")
        self.amorce_texte, self.amorce_tete, self.amorce_t, self.amorce_mesuree = prefixe, self._tete(), t, False
        texte = prefixe+(self._tete() if self.amorce_variante == 0 else "")
        messages = [{"role": "system", "content": self.fixe}, {"role": "user", "content": [texte26(texte)]}]
        self._compter("amorces")
        self.amorce.lancer((self.episode_uid, t), self.client.demander, messages, "prime", t, jetons=1)

    def _vue(self, jpeg, t, mode, cote):
        """The picture for the model, drawn on a copy of the raw frame."""
        l, h = self.vision.mapper.taille
        reduction = 1
        while reduction < 4 and max(l, h)//(reduction*2) >= cote:
            reduction *= 2
        natif = decoder26(jpeg, reduction)
        image = vue26(natif, self.vision.mapper, cote)
        horizon = self.p75+self.causal.delai*SIM_DT26
        return surimprimer26(image, self.vision, mode=mode, horizon=horizon, mortes=self.mortes,
                             garder=self._cibles())

    def _messages(self, jpeg, t):
        mode, cote, fluide = self._mode_image(t)
        image, marques = self._vue(jpeg, t, mode, cote)
        faits = self._faits(t, marques)
        corps = self._entete(t)+self._tete()+"\n".join(faits[1:])+"\nYour commands:"
        return [{"role": "system", "content": self.fixe},
                {"role": "user", "content": [texte26(corps), image26(image, fluide=fluide)]}], marques

    def _messages_stratege(self, jpeg, t, raison):
        image, _ = self._vue(jpeg, t, "clean", 1024)
        faits = self._faits(t, {})
        contenu = [texte26("PLAYBOOK so far:\n"+self.memoire.playbook()+"\nLOG:\n"+"".join(self.journal[-3:])
                           + "MEASURED NOW:\n"+"\n".join(faits)+f"\nStrategic review: {raison}")]
        if raison == "mort":
            for vue in self.autopsie:
                contenu.append(image26(self._vue(vue, t, "clean", 384)[0], fluide=True))
        elif raison == "stagnation" and self.vues_coach:
            _, vue = min(self.vues_coach, key=lambda x: abs(t-x[0]-20.))
            contenu += [texte26("THEN (20 s ago):"), image26(self._vue(vue, t, "clean", 384)[0], fluide=True),
                        texte26("NOW:")]
        contenu.append(image26(image, fluide=False))
        return [{"role": "system", "content": self.fixe_stratege}, {"role": "user", "content": contenu}]

    # ---- the strategist ----
    def _stratege(self, jpeg, t):
        fini = self.coach.prendre()
        if fini is not None:
            contexte, resultat, _ = fini
            if contexte[0] == self.episode_uid and resultat:
                sortie, coupe = resultat[:2]
                self._compter("stratege_coupes", int(coupe))
                if coupe:
                    sortie = sortie.rpartition("\n")[0]
                champs = champs25(sortie)
                champs.pop("TEST", None)
                self.memoire.integrer(champs, t)
                self._compter("stratege_utiles", bool(champs))
                self._compter("plans_stratege", "PLAN" in champs)
                nouveau = self.memoire.playbook()
                if nouveau != self.playbook:
                    self.playbook_attente = nouveau
                    if t-self.playbook_t >= PLAYBOOK_S26:
                        self.playbook, self.playbook_t, self.playbook_attente = nouveau, t, None
                if champs.get("STATE") in ("menu", "over") and self.vision.calme_s >= .15:
                    self._changer(champs["STATE"], t)
                elif champs.get("STATE") == "playing" and self.etat != "playing" and self.ecran_menu is not None:
                    if Ecran21(Image.fromarray(self.vision.rgb)).montre(self.ecran_menu) < .80:
                        self._changer("playing", t)
            elif resultat is None:
                self._compter("stratege_erreurs")
        if self.coach.future is not None or self.amorce.future is not None:
            return
        raison = ""
        if self.autopsie:
            raison = "mort"
        elif self.coach_t < 0 and t >= 6.:
            raison = "demarrage"
        elif self.etat == "playing" and t >= max(self.prochain_blocage, max(self.gain_t, self.nouveau_t)+22.):
            raison = "stagnation"
        elif self.coach_t >= 0 and t-self.coach_t >= 50.:
            raison = "veille"
        if raison:
            messages = self._messages_stratege(jpeg, t, raison)
            self._compter("coach_appels")
            reflexion = 0 if raison == "veille" else 200
            self.coach.lancer((self.episode_uid, self.epoque, t, raison), self.client.demander, messages, "coach", t,
                              jetons=420 if reflexion else 200, reflexion=reflexion)
            self.autopsie = ()
            self.coach_t, self.prochain_blocage = t, t+22.

    # ---- perception ----
    def _percevoir(self, obs, t, frame):
        retour = getattr(obs, "last_action", None) or {}
        self.chrono.confirmer(retour, frame)
        if any(isinstance(x, dict) and x.get("code") in ("reload", "relaunch") for x in retour.get("dropped") or ()):
            self._purger_espace()
            self._compter("rechargements")
            self._changer("menu", t)
        fps = IMAGES26
        nouvelles = [(float(ft), jpg) for ft, jpg in (getattr(obs, "frames", None) or ())
                     if self.vision.t is None or float(ft) > self.vision.t+1e-6][-4:]
        if not nouvelles or nouvelles[-1][0] < t-1e-6:
            nouvelles.append((t, obs.image))
        jeu = hud = 0
        rupture = camera = False
        for ft, jpg in nouvelles:
            self.vision.touches_tenues = bool(self.chrono.etat(int(round(ft*fps))-1) & AXES26.keys())
            scene = self.vision.voir(jpg, ft)
            self.cpu_ms.append(scene.cpu_ms)
            self.images_vues += 1
            f = int(round(ft*fps))
            if self.frame_vue is not None and scene.connue and f > self.frame_vue:
                self.causal.observer(self.vision.suivi.pistes, self.frame_vue, f, scene.camera)
                avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
                if avatar is not None and not avatar.perdu:
                    self.rotation.observer(avatar.vx, avatar.vy, self.chrono.usage(self.frame_vue, f, self.causal.delai))
            self.frame_vue = f
            jeu, hud = max(jeu, scene.playfield_cells), max(hud, scene.hud_cells)
            rupture, camera = rupture or scene.rupture, camera or scene.camera is not None
        self.causal.rotation = self.rotation.prouvee
        avant = self.causal.avatar
        self.vision.avatar = self.causal.juger(self.vision.suivi.pistes, t)
        if self.vision.avatar is not None and avant is None:
            self._compter("avatar_identifie")
            if self.avatar_t is None:
                self.avatar_t = t
        self.cellules_depuis = max(self.cellules_depuis, jeu)
        if self.entree is not None:
            self.entree["cellules"] = max(self.entree["cellules"], jeu)
        return retour, jeu, hud, rupture, camera

    def _lire_hud(self, obs, t, jeu, hud, rupture, actif):
        for genre, cle, avant, apres in self.hud.recevoir():
            texte = f"{genre} {cle} {avant:g}->{apres:g}"
            self.evenements.append((t, texte))
            if self.entree is not None:
                self.entree["evenements"].append(texte)
            if genre == "+SCORE":
                self.gain_t = t
                self._compter("gains_lus")
                self.vision.signaler_gain()
            elif genre == "-LIFE":
                self.vie_t = t
                self._compter("vies_perdues_lues")
                self.vision.signaler_mort()
            else:
                self._compter("changements_lus")
        boite = self.vision.mapper.roi_analyse()
        for cote in self.hud.barres.voir(self.vision.suivi.pistes, boite) if not rupture else ():
            self.evenements.append((t, f"-LIFE ({cote} bar dropped)"))
            self.vie_t = t
            self._compter("barres_baisse")
            self.vision.signaler_mort()
        if rupture or (self.vision.calme >= 1 and t-self.nouveaute_t >= 1.):
            self.nouveaute_t = t
            if self.hud.nouveaute.voir(self.vision.gris, boite):
                self.nouveau_t = t
                self._compter("ecrans_nouveaux")
        self.hud_lu = self.hud_lu or bool(self.hud.compteurs)
        inventaire = self.hud.inventaire()
        if inventaire != self.inventaire:                    # what did nothing before may work now
            self.inventaire = inventaire
            self.mortes.clear()
            self.clics_morts.clear()
        if self.hud.du(t, hud, modale=rupture):
            calme = self.etat != "playing" or not self._temps_reel(t) or self.vision.calme_s >= .6
            if self.hud.poster(obs.image, self.vision.lignes() if calme else [], t, actif, self.vision.regions_hud()):
                self._compter("lectures_hud")

    def _etat(self, t, jeu):
        """Menu, playing or over, from what is measured: the screen's layout, the player, the words read."""
        if self.ecran_menu is None and self.etat != "playing":
            self.ecran_menu = Ecran21(Image.fromarray(self.vision.rgb))
        if self.etat != "playing":
            ecran = Ecran21(Image.fromarray(self.vision.rgb))
            # the player found again by its look alone proves nothing: its keys must move it again
            if (jeu >= 2 and ecran.montre(self.ecran_menu) < .72) or (
                    t >= 2. and self.causal.avatar is not None and self.causal.jugement is not None):
                return self._changer("playing", t)
            return False
        mots = self.hud.mots
        if self.hud.t_lecture != self.fin_lecture_t and self.hud.t_lecture >= self.retour_t:
            self.fin_lecture_t = self.hud.t_lecture           # a new read, made in play
            for m in FIN26:
                if not m <= mots:
                    self.fin_absents[m] += 1
            if self.fin_cause is not None and self.hud.t_lecture >= self.retour_t+.4:
                if self.fin_cause <= mots:                   # play went on under the words that ended it
                    self.fin_ignores.add(self.fin_cause)
                self.fin_cause = None
        # the words of an end count when they appear: a help line shown since the first frame ends nothing
        fin = next((m for m in FIN26 if m <= mots and m not in self.fin_ignores and self.fin_absents[m] >= 2), None)
        if fin is not None and self.vision.calme_s >= .6 and t-self.hud.t_lecture <= 1.5:
            self.fin_cause = fin
            return self._changer("over", t)
        return False

    # ---- acting ----
    def _sequence(self, etapes, role, commande):
        return Action("sequence", {"steps": etapes}, {"phase26": role, "commande26": commande})

    def _envoyer_brut(self, ops, obs, t, role):
        """Raw commands: translated to the keys that really do what their names say, then compiled."""
        self.maintien = None
        traduits = []
        for op in ops:
            if op.touches and op.nom in ("tenir", "appui"):
                physiques = tuple(dict.fromkeys(self.causal.physique(k) for k in op.touches))
                if physiques != op.touches:
                    self._compter("touches_traduites")
                    op = replace(op, touches=physiques)
            traduits.append(op)
        programme = traduits
        if self._temps_reel(t) and len(programme) >= 2:
            programme, ponts = continuites26(programme)
            self._compter("taps_sur_maintien", ponts)
        if programme[-1].nom == "tenir" and programme[-1].ms is None:
            self.maintien = programme[-1]
            queue = max(650, round((self.declenchement()+.25)*1000), round((self.latence()+.50)*1000))
            programme = [*programme[:-1], replace(programme[-1], ms=queue)]
            self._compter("holds_ouverts")
        action, _, self.point = compiler21(programme, self.largeur, self.hauteur, self.point,
                                           cadre=self.vision.mapper.roi)
        self.dernier_ops, self.t_envoi = ops, t
        commande = ecrire21(ops)                              # the log names the keys the model asked for
        self._ouvrir(commande, t, "menu" if self.etat != "playing" else "brut")
        if len(ops) == 1 and ops[0].nom == "clic":
            self.entree["clic"] = ops[0].xy
        action.meta.update(phase26=role, commande26=commande)
        return action

    def latence(self):
        return median(self.latences)/1000. if self.latences else .25

    def declenchement(self):
        """Seconds before the end of a program at which the next request is sent (real-time chunking)."""
        return max(.22, min(.50, self.p75+.10))

    def _verifier_pas(self, t):
        """A step of a route was played: did the player move? A refused step is a wall, here."""
        if self.attente_pas is None:
            return True
        touche, depart, signature, quand = self.attente_pas
        if t-quand < .38 or self.vision.calme_s < .15:
            return False
        self.attente_pas = None
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        if avatar is not None and depart is not None:
            dx, dy = avatar.x-depart[0], avatar.y-depart[1]
            if abs(dx)+abs(dy) < 3.:
                self.pilote.grille.mur(depart[0], depart[1], touche)
                bloque = True
            else:
                self.pilote.grille.apprendre(touche, dx, dy)
                bloque = False
        else:
            bloque = self.cellules_depuis == 0
            if bloque:
                self.murs_ecran.setdefault(signature, set()).add(touche)
        if bloque:
            self._compter("routes_murs")
            self.file.clear()
            self._clore(t, f"{touche} is blocked here")
        self.sondes.effet(0 if bloque else 1)
        return True

    def _pas_route(self, obs, t):
        touche = self.file.popleft()
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        self.attente_pas = (touche, (avatar.x, avatar.y) if avatar is not None else None, self._signature(), t)
        self.cellules_depuis = 0
        self._compter("routes_pas")
        physique = self.causal.physique(touche)
        self.t_envoi, self.dernier_ops = t, [Op21("appui", touches=(touche,))]
        if self.entree is None:
            self._ouvrir(f"tap {touche}", t, "route")
        return Action("press_key", {"key": physique}, {"phase26": "route", "commande26": f"tap {touche}"})

    def _recevoir(self, t, ttc, calme):
        """Collect the actor's reply when there is one; returns an Ordre26 to start now, or None."""
        fini = self.job.prendre()
        if fini is None:
            return None
        contexte, resultat, ms = fini
        uid, epoque, debut, marques = contexte
        if uid != self.episode_uid:
            self._compter("reponses_autre_episode")
            return None
        self.latences.append(ms)
        if len(self.latences) >= 4:
            p75 = sorted(self.latences)[int(.75*(len(self.latences)-1))]/1000.
            self.p75 += .3*(p75-self.p75)
        if epoque != self.epoque or t-debut > 1.6 or (t-debut > PERIME_S26 and ttc < PERIME_TTC26):
            self._compter("reponses_perimees")
            self._compter("perimees_contact", int(epoque == self.epoque and t-debut <= 1.6))
            return None
        if resultat is None:
            self._compter("inference_erreurs")
            return None
        texte, coupe = resultat[:2]
        if len(resultat) > 2 and resultat[2][0]:
            self.cache_vu, self.amorce_mesuree = resultat[2], True
            self.jetons_vus[0] += resultat[2][0]
            self.jetons_vus[1] += resultat[2][1] or 0
        if coupe and ";" in texte:
            texte = texte.rpartition(";")[0]
        ordre = lire26(texte, macros=self.macros26, souris=self.avec_souris)
        self._compter("reponse_vide", int(not texte))
        if ordre is None:
            self._compter("actor_invalides")
            return None
        self._compter("actor_valides")
        if ordre.pointeur and ordre.pointeur[0] == "click":
            cible = marques.get(ordre.pointeur[1])
            if cible is None:
                self._compter("marques_inconnues")
                return None
            self._compter("clics_marques")
            op = Op21("clic", cible[0], boutons=("left",))
            return Ordre26(brut=(op,), texte=f"CLICK #{ordre.pointeur[1]}", pointeur=("mark", cible[1]))
        return ordre

    def step(self, obs, tools):
        try:
            action = self._decider(obs)
        except Exception as erreur:
            self.erreurs.append(f"{type(erreur).__name__}: {erreur}"[:200])
            self.statistiques["exceptions"] += 1
            self.causes_episode["exceptions"] += 1
            action = Action("skip", {}, {"phase26": "erreur"})
        if getattr(self, "chrono", None) is not None:
            self.chrono.envoyer(action)
        return action

    def _decider(self, obs):
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        info = getattr(obs, "info", None) or {}
        if self.dernier_t is None or t < self.dernier_t-.5:
            self.reset_episode(info, obs.image)
        self.dernier_t = t
        frame = getattr(obs, "frame", None)
        frame = int(frame) if isinstance(frame, (int, float)) else int(round(t*IMAGES26))
        held = getattr(obs, "held", None) or {}
        tenu = bool(held.get("keys") or held.get("buttons"))
        reste = max(0., float(getattr(obs, "program_left_s", 0.) or 0.))
        retour, jeu, hud, rupture, camera = self._percevoir(obs, t, frame)
        if not retour.get("ok", True):
            self._compter("actions_refusees")                 # refused, not restarted: nothing is purged

        # what kind of game runs: things move by themselves, or the player glides while a key is held
        repos = not tenu and not reste and t-self.t_envoi >= .38
        mobiles = any(p.vitesse >= 8. and p.age >= AGE_STABLE26 and p.id != self.causal.avatar and not p.texte
                      for p in self.vision.suivi.pistes)
        if self.etat != "playing":
            self.repos_mobile = self.suite_mobile = 0
        elif self._temps_reel(t):                            # already real time: any motion keeps it so
            if (repos and jeu >= 2) or mobiles or camera:
                self.autonome_jusque = t+12.
        else:                                                # the animation of a step is not a game that runs by
            libre = not tenu and not reste and t-self.t_envoi >= REPOS26     # itself: motion must go on, twice,
            bouge = jeu >= 2 or mobiles or camera            # well after the last input was sent; or never
            self.repos_mobile = self.repos_mobile+1 if libre and bouge else 0    # pause, whatever is pressed
            self.suite_mobile = self.suite_mobile+1 if bouge else 0
            if self.repos_mobile >= 2 or self.suite_mobile >= SUITE26:
                self.autonome_jusque = t+12.
        if self.etat == "playing" and tenu and 1 <= jeu <= 250 and any(o.nom == "tenir" for o in self.dernier_ops):
            self.tenue_mobile += 1
            if self.tenue_mobile >= 4:                       # longer than a probe's hold and one step's slide
                self.continu_jusque = t+12.
        elif not tenu:
            self.tenue_mobile = 0
        if rupture:                                          # a flash, a scroll or a new screen
            self.mortes.clear()
            self._compter("ruptures")

        self._lire_hud(obs, t, jeu, hud, rupture, tenu)
        interruption = self._etat(t, jeu)
        self._stratege(obs.image, t)
        self._amorcer(t)
        self.images.append((t, obs.image))
        if t-self.vue_coach_t >= 1.:
            self.vues_coach.append((t, obs.image))
            self.vue_coach_t = t

        # the effect of the last click, for the marks that did nothing
        e = self.entree
        if e is not None and e.get("clic") and not e.get("juge") and t-e["t"] >= .38:
            e["juge"] = True
            if e["cellules"] == 0 and not hud:
                self.clics_morts.append(e["clic"])
                if e.get("signature") is not None:
                    self.mortes.add(e["signature"])
                    self._compter("marques_mortes")
            self.sondes.effet(e["cellules"])
        elif e is not None and e["genre"] == "brut" and not e.get("juge") and t-e["t"] >= .5:
            e["juge"] = True
            self.sondes.effet(e["cellules"])

        discret = self.etat == "playing" and not self._temps_reel(t)
        self.pilote.discret = discret
        if not discret and (self.file or self.attente_pas is not None):
            self.file.clear()                                # the game runs by itself after all: a route of
            self.attente_pas = None                          # verified steps would wait for a still screen
            self._compter("routes_abandonnees")
        ttc = self.pilote.ttc()
        calme = discret and reste <= .05 and t-self.t_envoi >= .38 and self.vision.calme_s >= .15

        # Interrupt Guard: a menu, a game over, a reload: every key comes up before anything else
        if interruption:
            self.pilote.finir("screen changed")
            self._clore(t, "screen changed")
            self.maintien = None
            if tenu or reste:
                self._compter("release_all")
                return self._sequence(KeyState26.liberer(), "release_all", "RELEASE_ALL")

        ordre = self._recevoir(t, ttc, calme)
        if ordre is not None:
            if ordre.macro and ordre.pointeur and ordre.pointeur[0] == "mark":
                pass
            elif ordre.macro:
                meme = self.pilote.actif and (self.pilote.ordre.mouvement, self.pilote.ordre.pointeur) == (
                    ordre.mouvement, ordre.pointeur)
                if not meme:
                    self.reseau = None
                    self.file.clear()
                    self.pilote.prendre(ordre, t)
                    self._ouvrir(ordre.texte, t, "verbe")
                    self._compter("verbes_"+(ordre.mouvement[0] if ordre.mouvement else ordre.pointeur[0]))
                ordre = None
            if ordre is not None:
                if self.pilote.actif:
                    self.pilote.finir("replaced")
                    self._clore(t, "replaced")
                route = taps26(ordre.brut) if discret else None
                if route:
                    self.file.clear()
                    self.file.extend(route)
                    self._compter("routes_chargees")
                    self._compter("routes_longueur", len(route))
                    self._ouvrir(ecrire21(ordre.brut), t, "route")
                else:
                    self.reseau = (list(ordre.brut), ordre.pointeur[1] if ordre.pointeur else None)

        action = None
        if self.pilote.actif:
            etapes = self.pilote.piloter(t, self.directions, "left" in (held.get("buttons") or ()))
            if etapes is None:
                self._compter("verbes_fin_"+re.sub(r"\W+", "_", self.pilote.raison))
                self._clore(t, self.pilote.raison)
                if tenu or reste:
                    action = self._sequence(KeyState26.liberer(), "release_all", "RELEASE_ALL")
            elif etapes:
                self.t_envoi = t
                action = self._sequence(etapes, "verbe", self.pilote.ordre.texte)
        elif self.file or self.attente_pas is not None:
            if calme and self._verifier_pas(t) and self.file:
                action = self._pas_route(obs, t)
        if action is None and self.reseau and not self.pilote.actif:
            ouvert = self.maintien is not None
            if reste <= .22 or ouvert or rupture:
                ops, signature = self.reseau
                self.reseau = None
                action = self._envoyer_brut(ops, obs, t, "actor")
                if signature is not None:
                    self.entree["signature"] = signature

        # the next request: early enough that its reply lands as the running program ends
        tick = (info.get("grid_frames") or 4)/(info.get("fps") or IMAGES26)
        if self.job.future is None and not self.reseau and not self.file and self.attente_pas is None:
            if self.pilote.actif:
                pret = t-self.lance_t >= .19
            elif discret:
                pret = calme or reste <= 0 and t-self.t_envoi >= .8
            elif self.etat != "playing":                     # a menu: one input, then look at what it did;
                pret = reste <= 0 and t-self.t_envoi >= .4 and self.images_vues >= 4   # marks need 3 frames
            else:
                pret = reste <= 0 or reste-tick <= self.declenchement() or rupture
            if pret and (action is None or self.pilote.actif or not discret):
                messages, marques = self._messages(obs.image, t)
                self.marques = marques
                self._compter("actor_appels")
                self._compter("pipelined", int(reste > 0))
                self.lance_t = t
                self.job.lancer((self.episode_uid, self.epoque, t, marques), self.client.demander, messages,
                                "actor", t, jetons=JETONS_MACRO26 if self.macros26 else JETONS_BRUT26, ligne=True)
        if action is not None:
            return action

        # an open hold about to run out while its successor is still being computed: keep it down
        if (self.maintien is not None and 0 < reste <= .21 and self.job.future is not None
                and self.etat == "playing" and not rupture):
            op = self.maintien
            physiques = {self.causal.physique(k) for k in op.touches}
            if physiques == set(held.get("keys") or ()) and set(op.boutons) == set(held.get("buttons") or ()):
                relais, _, _ = compiler21([replace(op, touches=tuple(physiques), ms=400)], self.largeur, self.hauteur,
                                          self.point, cadre=self.vision.mapper.roi)
                relais.meta["phase26"] = "prolonger_hold"
                self._compter("holds_relais")
                return relais

        # probes: passive first, scripted only on proof that nothing answers
        if (self.etat == "playing" and self.job.future is None and not reste and not tenu and not self.file
                and self.attente_pas is None):
            stagnation = t-max(self.gain_t, self.nouveau_t, self.jeu_t or t)
            sonde = self.sondes.proposer(t, jeu_s=t-(self.jeu_t or t), stagnation_s=stagnation, ttc=ttc)
            if sonde:
                self._compter("sondes")
                return self._envoyer_brut(sonde, obs, t, "sonde")
        return Action("skip", {}, {"phase26": "pipeline" if reste or tenu else "attente"})

    # ---- reports ----
    def bilan26(self):
        cpu = sorted(self.cpu_ms)
        hud = self.hud
        return {"statistiques": dict(self.causes_episode),
                "cpu_ms": {"n": len(cpu), "p50": cpu[len(cpu)//2] if cpu else None,
                           "p95": cpu[int(.95*(len(cpu)-1))] if cpu else None},
                "ocr": {"lecteur": getattr(hud.lecteur, "nom", None) if hud else None,
                        "lectures": hud.lectures if hud else 0, "lignes": hud.lignes_lues if hud else 0,
                        "lignes_reseau": hud.lignes_reseau if hud else 0,
                        "ms_p50": median(hud.ms) if hud and hud.ms else None,
                        "hud": hud.texte() if hud else ""},
                "controle": {"avatar_t": self.avatar_t, "W": {k: [round(v, 2) for v in w] for k, w in self.causal.W.items()},
                             "preuves": {k: list(v) for k, v in self.causal.preuves.items()},
                             "anormales": self.causal.texte(), "retard_frames": round(self.causal.retard, 2),
                             "rotation": self.causal.rotation, "verbes": dict(self.pilote.compte),
                             "gravite": self.vision.gravite.g},
                "cache": {"entree": self.jetons_vus[0], "garde": self.jetons_vus[1],
                          "part": self.jetons_vus[1]/self.jetons_vus[0] if self.jetons_vus[0] else None},
                "erreurs": list(self.erreurs)}

    def fermer(self, delai=17.):
        """Wait for the workers of this agent (end of an episode in a bench)."""
        for fil in (self.job.fil, self.coach.fil, self.amorce.fil, self.hud.fil if self.hud else None):
            if fil is not None:
                fil.join(delai)
