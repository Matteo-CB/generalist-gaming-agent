"""Phase 28: the loop of Phase 27, with what its traces showed it lacked.

Measured on the Phase 27 runs (51 games on the engine of this phase):

- the coach's controllers knew the player in one game out of 51: they now read the Phase 26 hot lane, run on
  every frame, through a measured API (agent.vision_api28);
- on the game whose arrow keys are permuted, the loop scored 0.017 where Phase 26B, which measured the keys,
  scored 0.258: keys proven to move the player another way are translated, under a stricter gate;
- the coach and the player misplaced a button of a shop panel by 200 grid units: on a screen of the mouse with
  no player to steer, the still boxes are numbered by code and a click names a mark;
- a coach call was in flight during four player calls out of five, and the player's latency then had a tail
  twice as long (p95 893 ms against 503 ms): the coach is asked for a brief answer on small pictures when the
  game goes as planned, and its calls are spaced by their own duration while the player is the one playing;
- on still screens a command that did nothing was played again: what each command did from each settled
  screen is remembered, the animated cells left out, and a command verified sterile there is not replayed.

The effort asked of the coach is written in its turn, not in the template's field. The template writes that
field at the head of the system prompt: changing it between two calls makes the server read the whole
conversation again (measured: 0 cached tokens on the calls whose effort differed, 12 to 15 thousand on the
others). Only an audit, three times a game at most, pays that price for the template's own "xhigh".
That holds for the arms that route the coach. Without the routing the coach is asked as in Phase 27 ("low" for
the move of a turn game, "xhigh" for a controller to write again after one was refused or dropped): side by
side with 27-final on real games, ten minutes a game, the fourteen runs of this phase's arms - the arm with
nothing else of it included - all stood below its three, and that was the one thing they all shared (with
"xhigh" the coach also has nearly twice the tokens to answer in). Without the routing, the bricks and the
changes of the loop, the agent is 27-final request for request: a test holds it there.
Nothing here knows a game.
"""
from __future__ import annotations

import io
import re
from dataclasses import replace
from time import perf_counter
from urllib.error import HTTPError

import numpy as np
from PIL import Image

from agent.phase21 import FIGE21, RUPTURE21, cle21, ecrire21
from agent.phase27 import (ACTEUR27, ACTEUR_JETONS27, COACH27, COACH_JETONS27, MENU27, TOUR_VIF27, VUE_AVANT27,
                           AgentPhase27, lire27)
from agent.prolong27 import garde_coach27, image_diff27
from agent.protocole import Action
from agent.vision_api28 import (FAMILLES28, MARQUE_MORTE_S28, MARQUES_CALME28, SONDE_ETALON_MS28,
                                Bac28, Echo28, Etalon28, Perception28, Pilotage28, etiqueter28, marquer28, marques28,
                                resoudre28, texte_marques28)

ROUTINE_NATIF28 = False          # True: the brief effort goes through the template's field (and loses the cache)
ROUTINE_COTE28 = 512             # long side of the coach's pictures on a routine turn
ROUTINE_GAIN28 = 30.             # a score that rose within this many seconds: the game goes as planned
ROUTINE_DEBUT28 = 3              # coach turns of a game that are never routine: it is still being understood
CHARGE28 = 1.                    # while the player plays, the coach rests as long as its last call took
REPOS_MAX28 = 12.                # and never longer than this: a call of the usual length (7 s every 15 s) is not
                                 # delayed at all, only the long ones are kept from following each other
SOURIS28 = re.compile(r"\b(?:mouse|click(?:s|ing|ed)?|drag(?:s|ging|ged)?|touch|tap(?:s|ping)?|pointer)\b", re.I)
                                 # whole words: "Touching a spike costs a life" names no mouse
FLECHES28 = re.compile(r"\barrow", re.I)
WASD28 = re.compile(r"wasd|\bw\W{0,3}a\W{0,3}s\W{0,3}d\b", re.I)
SONDES_JOUEUR28 = 2              # times a game each direction key is pressed alone to find what the keys move ...
SONDE_JOUEUR_S28 = 15.           # ... this many seconds apart
REBONDS28 = 3                    # returns to the opening layout in a row, each after ...
REBOND_ENVOIS28 = 2              # ... this many commands of the model at most, and the start step stands back ...
REPLI_S28 = 6.                   # ... for this long
DEFILE28 = .25                   # mean share of the cells that change while the player moves beyond which the
DEFILE_N28 = 8                   # view scrolls, over this many decisions at least ...
CAMERA_N28 = 3                   # ... or decisions on which the hot lane measured a shift of the whole view
REPRISE_VIF28 = 5                # decisions in a row (one second) the game must move for a paused controller to
                                 # play again without waiting for the coach
CALME_SUR28 = 5                  # still decisions (one second) on an opening layout the coach read as play before
                                 # a start input is tried again
BREF28 = ("ROUTINE CHECK: the game is going on as planned. Keep your thinking brief and focused, moving directly to "
          "the conclusion; change the PLAN only where the screenshots contradict it.")
# The command language as the player is taught it, for an engine that decodes under a regular expression: one to
# eight commands joined by "; ", coordinates on the 0-999 grid or the number of a mark, the keys the prompt names.
# Written with nothing but classes, groups, alternatives and "?" (what every grammar backend reads alike). No
# "type": letters are tapped, and a sentence must not be able to pass as text to type.
_N28 = "[0-9][0-9]?[0-9]?"
_MS28 = "[0-9][0-9]?[0-9]?[0-9]?"
_P28 = "("+_N28+" "+_N28+"|#[0-9][0-9]?)"
_K28 = "(Arrow(Left|Right|Up|Down)|Space|Enter|Escape|Shift|Tab|Backspace|Control|[a-z0-9])"
_KS28 = _K28+("(\\+"+_K28+")?")*3
_C28 = ("(click "+_P28+"|rclick "+_P28+"|clicks "+_P28+" [0-9][0-9]?|move "+_P28+"( "+_MS28+")?"
        "|drag "+_N28+" "+_N28+" "+_N28+" "+_N28+"|scroll "+_N28+" "+_N28+" -?"+_N28
        + "|tap "+_K28+"( [0-9][0-9]?)?|hold "+_KS28+"( "+_MS28+")?"
        "|hold ("+_KS28+"\\+)?(Mouse|RMB) "+_N28+" "+_N28+"( "+_MS28+")?|wait "+_MS28+")")
GRAMMAIRE28 = _C28+("(; "+_C28+")?")*7
GRAMMAIRE_COURTE28 = _C28+"(; "+_C28+")?"      # two commands at most: see AgentPhase28._poser_acteur
ETAT28 = ("You see one screenshot of a browser game. Is the game itself being played on it right now, or does it "
          "show a title, menu, pause, level-complete or game-over screen? Answer with one word: playing, menu or over.")
GRAMMAIRE_ETAT28 = "(playing|menu|over)"
RELIRE_ECART28 = 2.              # seconds between two readings of the same menu by the fast player ...
RELIRE_MAX28 = 4                 # ... which reads it this many times at most
RELIRE_DEMENTI_S28 = 8.          # a coach request issued within this long after the fast player's "playing" and
RELIRE_DEMENTIS28 = 2            # answered "menu" contradicts it; after this many, the fast player reads no more
                                 # menus in that game (a controller resumed on a menu keeps the game from restarting)
VUE_VIVE28 = 448                 # long side of the player's picture of NOW while a keyboard game moves (640 else)
GRAMMAIRE_ECHECS28 = 2           # calls in a row that fail under the grammar (a timeout, a broken reply) before it
                                 # is dropped for the session; a refusal of the engine drops it at once


class AgentPhase28(AgentPhase27):
    def __init__(self, client=None, *, pilotes=True, api=False, echo=False, etalon=True, marques=True, routage=True,
                 depart=True, menu=True, reprise=True, grammaire=False, relecture=False, prefixe=False,
                 court=False, vive=False):
        self.avec_vive = bool(vive)                          # the player's picture: smaller while a keyboard game moves
        self.avec_prefixe = bool(prefixe)                    # the player's request: what is stable with its instructions
        self.court = bool(court)                             # the player's reply: two commands at most
        self.avec_relecture = bool(relecture)                # a menu the coach read, read again by the fast player
        # the player's reply decoded under the command language; for the session, until an engine refuses it
        self.grammaire_active, self.grammaire_echecs = bool(grammaire), 0
        self.api, self.avec_echo = bool(api), bool(echo)
        self.avec_etalon, self.avec_marques, self.routage = bool(etalon), bool(marques), bool(routage)
        # the three changes of the loop itself, each of which a side-by-side bench can switch off: the start
        # step that stands back, the coach's command for a menu played at once, the controllers that play again
        self.avec_depart, self.avec_menu, self.avec_reprise = bool(depart), bool(menu), bool(reprise)
        self.bac28 = Bac28() if self.api and pilotes else None
        self.obs28 = None
        self.perception = None
        self.lecteur28 = None                                # the HUD reader, loaded once for the session
        super().__init__(client, pilotes=pilotes, bouclier=False)
        self.statistiques.update({nom: 0 for nom in (
            "perceptions28", "erreurs_perception28", "touches_traduites28", "marques_montrees28", "clics_marques28",
            "marques_inconnues28", "marques_mortes28", "coach28_routines", "coach28_reduits", "coach28_reports",
            "coach28_moyens", "coach28_audits", "echo_vetos28", "echo_substitutions28", "sondes_etalon28",
            "sondes_joueur28", "codes_etiquetes28", "departs_evites28", "replis_depart28", "conseils_menu28",
            "lectures_perimees28", "menus_perimes28", "reprises_pilote28", "etalons_fermes28",
            "reponses_grammaire28", "grammaires_coupees28", "relectures28", "menus_relus28", "relectures_dementies28", "vues_vives28")})

    # ---- a game ----
    def _nouvelle(self):
        super()._nouvelle()
        if self.perception is not None:
            if self.perception.hud is not None:
                self.lecteur28 = self.perception.hud.lecteur or self.lecteur28
            self.perception.fermer(0.)
        self.perception = None                               # built on the first frame: it needs the screen's size
        self.etalon = Etalon28()
        self.echo = Echo28() if self.avec_echo else None
        self.souris = True
        self.famille = None                                  # the direction keys the controls name: arrows or WASD
        self.sondes_joueur, self.sonde_joueur_t = 0, -1e9
        self.sonde_fin = -1e9                                # game time until which a probe of the keys is running
        self.vif28 = 0                                       # decisions in a row the screen has moved
        self.relu = (-1e9, 0, -1e9)                          # (the coach's reading read again, times, last time)
        self.relu_joue_t = -1e9                              # when the fast player last read a menu as left
        self.relu_dementis = 0                               # times the coach then read a menu all the same
        self.defile28, self.defile_n, self.camera_n, self.etalon_ferme = 0., 0, 0, False
        self.ouverture_jeu = ""                              # why the opening layout is the game's own: "coach", "patience"
        self.demande_sur = None                              # (time of the coach's request, the frame showed that layout)
        self.rebonds, self.envois_absent, self.repli_t = 0, 0, -1e9
        self.calme_sur, self.reduit_sur, self.tenu28, self.depart_t = 0, None, False, 0.
        self.marques_mortes, self.marques_nommees = {}, []
        self.coach_fin_t, self.coach_duree, self.reporte = None, 0., False
        if self.pilotes and self.api:
            self.pilotage = Pilotage28(self.bac28, self._mesures28)

    def step(self, obs, tools):
        self.obs28 = obs
        action = super().step(obs, tools)
        if self.perception is not None and self.delegue is None:
            try:
                self.perception.envoyer(action)              # the timeline of the keys is rebuilt from every action
            except Exception:
                self.statistiques["erreurs_perception28"] += 1
        return action

    # ---- the start step ----
    def _conseil_menu(self, t):
        """The coach's command for the screen it has just read as a menu or a game over, while it may still play
        (unspent, twelve seconds old at most, written for this very screen), else None."""
        if not self.avec_menu or self.tour or self.conseil is None or self.reduit is None or not (
                self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.):
            return None
        raison = garde_coach27(self.conseil, t, self.cadre.ecran, self.reduit,
                               self.sans_effet.get(cle21(self.reduit), ()))
        return None if raison else self.conseil

    def _depart(self, image, t):
        """The start step of the loop (keys and clicks that may start a game, sent while the frame shows the
        layout of the opening screen), kept for what it is good at: leaving a title screen, and restarting at
        once a game whose end shows that title again. It stands back in four cases, each one measured.

        The layout is the game's own. A clicker's panel, a board, a HUD keep the opening layout while the
        game is played, and each time the frame came back to it the step took the game from the model for
        up to ten seconds: on twenty web games, every arm, 15 to 18 % of the decisions, in seven games
        (100 s of 180 on a shop game whose score was then the idle score; sweeps of blind clicks on two
        puzzles). The proof asked is strict, because a game that restarts on its title every few seconds
        lives on this step: either ten seconds of start inputs did not leave the screen, or the coach read
        as a game in play a request that was issued while the frame showed that layout, with no scene break
        since. On the coach's reading alone, a second of a perfectly still screen gives the step back.

        The coach reads a menu or a game over: the step is then the right tool, and it runs - except while
        a command of the coach for that very screen is waiting, which plays first (see _acteur).

        The step and the model undo each other: its candidate leaves the layout, one or two commands of the
        model bring it back, three times in a row (measured on a game whose end screen keeps the title's
        layout: 80 s of 600 in that exchange, the model's two-click way through the menu cut each time).
        The model then gets that screen for six seconds."""
        if not self.avec_depart:
            return super()._depart(image, t)
        etait, jouait = self.sur_ouverture, self.modele_joue
        memo = (self.candidat_i, self.dernier_candidat, self.a_marche)
        ecoule, self.depart_t = t-self.depart_t, t
        ops = super()._depart(image, t)
        sur, tenu, self.tenu28 = self.sur_ouverture, self.tenu28, False
        if self.demande_sur is not None and self.demande_sur[0] == t:
            self.demande_sur = (t, sur)                      # the coach was asked at this very decision: on this frame
        if not sur:
            if etait:
                self.envois_absent = 0
                if tenu:                                     # left by the model's input, not by a start candidate
                    self.a_marche = memo[2]
            self.calme_sur, self.reduit_sur = 0, None
            return None
        if not etait and self.statistiques["sorties_depart21"]:      # back on the opening layout
            self.rebonds = self.rebonds+1 if self.envois_absent <= REBOND_ENVOIS28 else 0
            if self.rebonds >= REBONDS28:
                self.rebonds, self.repli_t = 0, t+REPLI_S28
                self.statistiques["replis_depart28"] += 1
        if etait and not jouait and self.modele_joue:        # ten seconds of start inputs did not leave it
            self.ouverture_jeu = "patience"
        calme = (self.reduit is not None and self.reduit_sur is not None and self.reduit_sur.shape == self.reduit.shape
                 and float(np.abs(self.reduit-self.reduit_sur).mean()) < FIGE21)
        self.calme_sur, self.reduit_sur = (self.calme_sur+1 if calme else 0), self.reduit
        if ops is None:
            return None
        menu = self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.
        if (self._conseil_menu(t) is not None or t < self.repli_t or (not menu and (
                self.ouverture_jeu == "patience" or (self.ouverture_jeu == "coach" and self.calme_sur < CALME_SUR28)))):
            self.candidat_i, self.dernier_candidat = memo[:2]            # no start input was sent
            self.ouverture_t += max(0., ecoule)              # the stay's ten seconds count start inputs only
            self.tenu28, self.etat_semantique = True, "PLAYING"
            self.statistiques["depart21"] -= 1
            self.statistiques["departs_evites28"] += 1
            return None
        return ops

    # ---- what code measures, every decision ----
    def _percevoir28(self, info, t):
        obs = self.obs28
        if self.pas == 1:
            controles = str(info.get("controls", "") or "")
            self.souris = not controles.strip() or bool(SOURIS28.search(controles))
            self.famille = 0 if FLECHES28.search(controles) else 1 if WASD28.search(controles) else None
        try:
            if self.perception is None:
                largeur, hauteur = int(info.get("width") or 0), int(info.get("height") or 0)
                if not largeur or not hauteur:
                    largeur, hauteur = Image.open(io.BytesIO(obs.image)).size
                self.perception = Perception28(largeur, hauteur, hud=self.api, lecteur=self.lecteur28)
            en_vol = self.en_cours is not None and self.en_cours["cmd"] != "skip" and t-self.en_cours["t"] < 2.
            self.perception.voir(obs, t, actif=en_vol)
            self.statistiques["perceptions28"] += 1
            if self.avec_etalon and self._vue_defile28():
                if not self.etalon_ferme:                    # a view that scrolls: no key is read on it
                    self.etalon_ferme = True
                    self.statistiques["etalons_fermes28"] += 1
                    for famille in range(len(FAMILLES28)):
                        if famille not in self.etalon.retirees:
                            self.etalon._retirer(famille, "defilement")
            elif self.avec_etalon:
                self.etalon.juger(self.perception.causal)
                self.etalon.surveiller(self.perception.causal, self.perception.chrono)
            if self.echo is not None:
                retour = getattr(obs, "last_action", None) or {}
                frame = getattr(obs, "frame", None)
                self.echo.voir(self.perception, int(frame) if isinstance(frame, (int, float)) else int(round(t*20)),
                               retour.get("frame"))
        except Exception as erreur:
            self.statistiques["erreurs_perception28"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"perception: {type(erreur).__name__}: {erreur}"[:160]])[-12:]
        self.marques_mortes = {s: quand for s, quand in self.marques_mortes.items() if t-quand <= MARQUE_MORTE_S28}

    def _mesures28(self, t):
        """(state, description) for the controllers' sandbox, on the grid the commands are written on."""
        if self.perception is None:
            return {"choses": [], "moi": None, "t": 0.}, "THINGS: nothing is measured yet."
        etat = self.perception.etat(self.cadre.ecran, t, self.echo.verdicts() if self.echo is not None
                                    and self.echo.etat is not None else None)
        return etat, self.perception.decrire(etat, t)

    def _marques_dues(self, t):
        """The marks to draw now: on a game of the mouse, on a calm screen (a menu, a shop, a panel: at most a
        twentieth of the cells move), while no player is steered by keys, when the hot lane sees a row of boxes.
        Nothing in a game of keys, nothing in the middle of the action, nothing while a controller plays."""
        p = self.perception
        if not (self.avec_marques and self.souris and p is not None):
            return {}
        menu = self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.
        if (p.causal.avatar is not None and not menu) or (self.pilotage is not None and self.pilotage.joue):
            return {}
        if not menu and float(p.cellules.mean()) > MARQUES_CALME28:
            return {}
        try:
            marques = marques28(p.vision, self.cadre.ecran, set(self.marques_mortes))
        except Exception:
            return {}
        return marques

    def _vue_defile28(self):
        """True once this game's view is known to scroll. When the camera follows the player, the scenery goes
        against the keys: a piece of it followed as a thing is "a player whose keys are inverted", proven by
        every push (measured on a public game with plain keys, side by side with 27-final: ArrowUp proven
        to go down and ArrowRight left, a table opened and 34 commands inverted; the replay of 219 recorded
        games with plain keys had none of that kind). The keys are read on fixed views only: a view scrolls
        when the hot lane measures a shift of the whole view, or when a quarter of the cells change while
        the player moves."""
        if self.etalon_ferme:
            return True
        p = self.perception
        self.camera_n += int(p.camera is not None)
        avatar = p.causal.avatar
        vitesse = p.vitesses.get(avatar) if avatar is not None else None
        if vitesse is not None and abs(vitesse[0])+abs(vitesse[1]) >= 4.:
            part = float(p.cellules.mean())
            self.defile28 = part if not self.defile_n else .9*self.defile28+.1*part
            self.defile_n += 1
        return self.camera_n >= CAMERA_N28 or (self.defile_n >= DEFILE_N28 and self.defile28 > DEFILE28)

    def _sonde_joueur(self, t):
        """A program that presses each direction key alone, or ''. The player is the thing the keys move, and
        the causal matrix names it from pushes of one key at a time; the model's own inputs mix keys with
        fire and jump (measured with mixed inputs: the player named in no web game out of twenty in 45 s).
        So when the controls name direction keys, the coach says the game is in play and no player is known,
        each key is pressed once, opposite keys one after the other so that most games end where they
        began. Twice a game at most."""
        p = self.perception
        if not self.api and self.etalon_ferme:               # (without the measured API the player is named for
            return ""                                        # the keys' sake alone)
        if (self.famille is None or p is None or p.causal.avatar is not None or p.causal.rotation
                or self.sondes_joueur >= SONDES_JOUEUR28 or t-self.sonde_joueur_t < SONDE_JOUEUR_S28
                or not self.etat_coach.startswith("playing") or t-self.etat_coach_t > 30. or self.fige >= 3):
            return ""
        self.sondes_joueur, self.sonde_joueur_t = self.sondes_joueur+1, t
        self.statistiques["sondes_joueur28"] += 1
        return "; ".join(f"hold {touche} {SONDE_ETALON_MS28}" for touche in FAMILLES28[self.famille])

    def _sonde_touches(self, t):
        """The probe of the keys that is due now (each key alone, to check them once the player is named or to
        settle a suspicion), or ''."""
        if not self.avec_etalon or self.perception is None:  # (a frozen screen is no reason to wait: keys that
            return ""                                        # cancel each other freeze the player)
        sonde = self.etalon.sonde(self.perception.causal, t, self.famille)
        if sonde:
            self.statistiques["sondes_etalon28"] += 1
            self.sonde_fin = t+self.latence+.4*sonde.count("hold ")+.2
        return sonde

    def _piloter(self, t, delta, refus, largeur, hauteur, cle):
        """A running controller, except while the keys are probed: a probe is each key alone, and a controller
        that plays over it leaves nothing to read (measured with the model on the permuted-keys bench game:
        three probes, a controller playing 451 decisions of 510, no key proven, no table). The probe of the
        keys also takes its turn from the controller - with permuted keys the controller plays wrong until
        the table is open, and with plain keys it costs 1.6 s once."""
        if t < self.sonde_fin and not refus and delta <= RUPTURE21:
            return Action("skip", {}, {"phase21": "engage"})
        if self.pilotage.joue and not (self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.):
            sonde = self._sonde_touches(t)
            if not sonde and self.avec_etalon and self.perception is not None and self._pilote_sans_joueur():
                # the controller asks for the player and gets none, and the player is named from key presses:
                # a controller that waits for it stands still for ever (measured with the model on the dodging
                # bench game: fifty seconds of a hundred and twenty on `wait 100`). The keys are pressed for it
                sonde = self._sonde_joueur(t)
                if sonde:
                    self.sonde_fin = t+self.latence+.4*sonde.count("hold ")+.2
            if sonde:
                return self._envoyer(lire27(sonde), "sonde", largeur, hauteur, t, cle)
        return super()._piloter(t, delta, refus, largeur, hauteur, cle)

    def _pilote_sans_joueur(self):
        """The running controller asked s.player() in one of its last three calls and was given nothing."""
        return any(len(q) >= 3 and q[0] == "player" and not q[2]
                   for trace, _ in list(self.pilotage.trace)[-3:] for q in trace)

    def _relire_menu(self, t):
        """True when the fast player has just read as a game in play the screen the coach read as a menu.

        The coach's "menu" or "over" holds for twenty seconds, and for as long a controller it paused stays
        out: it comes back on the coach's next reply. On 27-final's own runs, once a controller had played
        it was out 41 % of the time that followed (twenty web games: 37 pauses, 15 s each in the middle);
        on the public games a pause on a menu lasted 14 s in the middle, and 48 times of 73 the coach then
        resumed the very same controller. The game had usually started again within seconds - by the start
        step, by the fast player - and the fast player, slower by an order of magnitude, played the first
        seconds of every run. So once the screen has moved for a second under a paused controller, the fast
        player is asked for the state of the screen alone, one word: "playing" ends the coach's reading
        (and the controller plays again at this very decision); a coach reply that was asked before that
        and still says menu is a reading of the screen that was left."""
        p = self.pilotage
        if (not (self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.) or self.tour or p is None or p.joue
                or p.source is None or p.essai is not None or self.obs28 is None
                or not str(getattr(p, "pause", "") or "").startswith("handed back")):
            return False
        lu, fois, quand = self.relu if self.relu[0] == self.etat_coach_t else (self.etat_coach_t, 0, -1e9)
        if self.relu_dementis >= RELIRE_DEMENTIS28 or self.vif28 < REPRISE_VIF28 or t-self.rupture_t < 1. or fois >= RELIRE_MAX28 or t-quand < RELIRE_ECART28:
            return False
        self.relu = (lu, fois+1, t)
        client, nu = self.client, self.client.echantillon
        debut = perf_counter()
        try:
            vue = self.cadre.vue(Image.open(io.BytesIO(self.obs28.image)).convert("RGB"))
            if self.grammaire_active:
                client.echantillon = {**nu, "regex": GRAMMAIRE_ETAT28}
            mot = client.demander(ETAT28, [vue], "The screenshot is NOW. One word:", 4, ligne=True)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            return False
        finally:
            client.echantillon = nu
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.statistiques["relectures28"] += 1
        if not re.sub(r"[^a-z]", " ", mot.lower()).split()[:1] == ["playing"]:
            return False
        self.etat_coach_t, self.relu_joue_t = -1e9, t
        self.statistiques["menus_relus28"] += 1
        return True

    def _reprendre_pilote(self, t, delta=None):
        """A controller that the guard paused (a menu, a scene break, a screen that stopped moving) plays again
        once the game has moved for a second, with no menu read by the coach. It used to wait for the
        coach's next reply to say CODE: keep: some ten seconds of the fast player's half-second replies
        after every game over, every new level, every pause of the game (over the episodes of this phase:
        120 such pauses in the last eight events of 80 games, and the coach itself noting "controller is
        paused" in 20 games of 38)."""
        if delta is not None:
            self.vif28 = self.vif28+1 if FIGE21 <= delta <= RUPTURE21 else 0
        p = self.pilotage
        if (not self.avec_reprise or p is None or p.joue or p.source is None or p.essai is not None or self.tour
                or not str(getattr(p, "pause", "") or "").startswith("handed back")):
            return
        if self.vif28 < REPRISE_VIF28 or t-self.rupture_t < 1. or (self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.):
            return
        p.joue, p.immobile, p.erreurs = True, 0, 0
        p.compte["reprises"] += 1
        p._evenement(t, "controller resumed: the game moves again")
        self.statistiques["reprises_pilote28"] += 1

    def _conseiller(self, info, t, delta, refus, cle):
        self._percevoir28(info, t)
        if self.avec_reprise and self.etat_coach in MENU27 and self.rupture_t > self.etat_coach_t > -1e8:
            # the coach read a menu or a game over, and the whole scene has changed since: that screen was
            # left. Its reading held for twenty seconds whatever happened, and for as long the controller
            # stayed handed back and a new version waited untested (a game restarted two seconds after its
            # end was played by the fast player alone until the coach's next reply)
            self.etat_coach_t = -1e9
            self.statistiques["menus_perimes28"] += 1
        self._reprendre_pilote(t, delta)
        if self.avec_relecture and self._relire_menu(t):
            self._reprendre_pilote(t)
        if self.coach.boite is not None and self.coach.fil is not None and not self.coach.fil.is_alive():
            self.coach_fin_t, self.coach_duree = t, max(0., t-self.coach.boite["t"])
        super()._conseiller(info, t, delta, refus, cle)

    # ---- acting ----
    def _traduire(self, ops):
        if not self.etalon.tables:
            return ops
        sortie, change = [], False
        for op in ops:
            if op.touches and op.nom in ("tenir", "appui"):
                physiques = self.etalon.traduire(op.touches)
                if physiques != op.touches:
                    op, change = replace(op, touches=physiques), True
            sortie.append(op)
        return sortie if change else ops

    def _autre_coup(self, commande):
        """A program that moved the screen elsewhere in this game and was never played from this screen."""
        for cmd, _, vifs in self.journal27.usage(12):
            if vifs and cmd.lower() != commande.lower() and not self.echo.essayee(cmd):
                ops = lire27(cmd)
                if ops and ecrire21(ops) == cmd:
                    return ops
        return []

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle):
        self.envois_absent += bool(ops) and not self.sur_ouverture      # what is played away from the opening layout
        commande = ecrire21(ops) if ops else ""
        if self.echo is not None and mode in ("acteur", "repete") and commande and self.echo.sterile(commande):
            self.statistiques["echo_vetos28"] += 1           # verified twice from this exact screen: nothing
            ops = self._autre_coup(commande)
            commande, mode = (ecrire21(ops), "echo") if ops else ("", mode)
            self.statistiques["echo_substitutions28"] += bool(ops)
        physiques = self._traduire(ops)
        action = super()._envoyer(physiques, mode, largeur, hauteur, t, cle)
        if physiques is not ops:                             # the log names the keys the model asked for
            self.statistiques["touches_traduites28"] += 1
            self.suivant["cmd"] = commande or "skip"
            if self.suivant["ops"] is not None:
                self.suivant["ops"] = ops
            action.meta["phase21"] = f"{mode}: {self.suivant['cmd']}"[:200]
            action.meta["phase28"] = f"keys: {ecrire21(physiques)}"[:120]
        if self.echo is not None:
            self.echo.jouer(commande, round(20*self.suivant["engage"]))
        if mode == "acteur" and self.marques_nommees:
            self.suivant["marques"] = self.marques_nommees
        self.marques_nommees = []
        return action

    def _clore(self, entree):
        super()._clore(entree)
        if entree is not None and entree.get("marques") and entree["change"] is not None and entree["actif"] < FIGE21:
            for signature in entree["marques"]:              # a click on a mark that changed nothing: left out a while
                self.marques_mortes[signature] = entree["t"]
                self.statistiques["marques_mortes28"] += 1

    def _rendre(self, t, raison):
        super()._rendre(t, raison)
        if self.perception is not None:
            self.perception.reprendre()

    # ---- the player ----
    def _poser_acteur(self, vues, texte, temperature, avant):
        """One request of the player. The game takes a reply at the first point of its 200 ms grid after it
        arrives: side by side on real games, the player's replies took effect 600 ms after the frame they
        answer four times in five on the games where the call lasts 310 to 390 ms, and 400 ms after it where
        the call lasts 255 to 280 ms. Over 112 games of ten minutes the call lasted 45 ms, plus 0.146 ms for
        each token of the request the engine does not read from its cache (1 000 to 1 500 of them: the
        pictures, and the whole text of the user turn, since the pictures come first in it), plus 5.7 ms for
        each token of the reply (12 to 24).

        `avant` is what does not change from one reply to the next (the brief, the coach's notes, the
        lessons): it goes after the instructions, in the system message. Measured, and kept out of the arm
        this phase submits: on three real web games (HF, 12 games of two minutes) the engine read 768 tokens
        from its cache with it as without it, the call lasted 369 ms against 364 in the middle, and no reply
        of any arm took effect at 400 ms; written before the pictures in the user turn it was no better
        (38 % cached against 36 %, and longer replies). Replies of two commands at most (`court`) shorten
        the slow tail (a reply taking effect at 800 ms or later: 7 % against 17 %) and not the middle. What
        weighs in the call is the pictures (800 tokens of 1 200 not cached)."""
        client = self.client
        if not avant:
            return client.demander(ACTEUR27, vues, texte, ACTEUR_JETONS27, ligne=True, temperature=temperature)
        corps = {"model": client.modele, "max_tokens": ACTEUR_JETONS27, "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True, "stop": ["\n"],
                 "messages": [{"role": "system", "content": ACTEUR27+"\n\nTHIS GAME:\n"+avant},
                              {"role": "user", "content": [*map(client._image, vues), {"type": "text", "text": texte}]}]}
        corps.update(client.echantillon)
        choix, _ = client._poster(corps, 15, "actor")
        message = choix.get("message") or {}
        sortie = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", sortie).strip()

    def _demander_acteur(self, vues, texte, temperature, avant=""):
        """The player's reply. With the grammar, the engine itself holds it to the command language. Side by
        side on real games, ten minutes a game, 27-final and every arm of this phase alike, one reply of the
        player in six was no command at all - a sentence about the screen, the game's own text copied, the
        opening of a tool call (14 to 22 % of the replies on three games of four) - and that decision played
        the last command again or nothing. An engine that refuses the constraint is asked again without it
        at once, and for the rest of the session; two calls in a row that fail under it drop it too."""
        client = self.client
        if not self.grammaire_active:
            return self._poser_acteur(vues, texte, temperature, avant)
        nu = client.echantillon
        client.echantillon = {**nu, "regex": GRAMMAIRE_COURTE28 if self.court else GRAMMAIRE28}
        try:
            reponse = self._poser_acteur(vues, texte, temperature, avant)
            self.grammaire_echecs = 0
            self.statistiques["reponses_grammaire28"] += 1
            return reponse
        except Exception as erreur:
            self.grammaire_echecs += 1
            if not (isinstance(erreur, HTTPError) and 400 <= erreur.code < 600) and self.grammaire_echecs < GRAMMAIRE_ECHECS28:
                raise
            self.grammaire_active = False
            self.statistiques["grammaires_coupees28"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"grammar dropped: {type(erreur).__name__}: {erreur}"[:160]])[-12:]
        finally:
            client.echantillon = nu
        return self._poser_acteur(vues, texte, temperature, avant)

    def _acteur(self, image, info, t, refus, cle):
        conseil = self._conseil_menu(t)
        if conseil is not None:                              # the coach read this menu and wrote the way through it:
            conseil["pris"] = True                           # its command plays now, whole (the next decisions wait
            self.statistiques["conseils_menu28"] += 1        # for its end), instead of one more guess of the player
            return conseil["cmd"]
        sonde = self._sonde_touches(t) or (self._sonde_joueur(t) if self.avec_etalon and self.perception is not None
                                            else "")
        if sonde:
            self.sonde_fin = max(self.sonde_fin, t+self.latence+.4*sonde.count("hold ")+.2)
            return sonde
        texte = [self._brief(info), self._temps(info, t)]
        if self.notes:
            texte.append("NOTES from your coach:\n"+self.notes)
        lecons = self.notes27.texte(t)
        if lecons:
            texte.append("LESSONS from earlier failures in this game:\n"+lecons)
        cles = self.etalon.texte()
        if cles:
            texte.append(cles)
        avant = ""
        if self.avec_prefixe:                                # the brief, the notes, the lessons, the keys: they change
            avant = "\n".join([texte[0], *texte[2:]])        # when the coach replies, not at every reply of the player
            texte = [texte[1]]
        texte.append("Recent inputs (oldest first):\n"+self._journal(4))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        transitions = self.echo.texte() if self.echo is not None else ""
        if transitions:
            texte.append(transitions)
        vue = self.cadre.vue(image)
        marques = self._marques_dues(t)
        montree = vue
        if marques:
            montree = marquer28(vue, marques)
            texte.append(texte_marques28(marques))
            self.statistiques["marques_montrees28"] += 1
        if self.avec_vive and not self.souris and not self.fige and not marques:
            # The pictures are two thirds of what the engine reads anew at each reply (800 tokens of 1 200), and
            # the call lasts 0.146 ms for each: at 640 the reply takes effect 600 ms after the frame it answers
            # nine times in ten. In a game of the keyboard whose screen moves, what counts is where things are
            # and when, not the small print: the picture is made smaller there. A screen that stands still, a
            # game of the mouse, a screen with marks keep the whole picture: there a click must land.
            # Measured, and kept out of the arm this phase submits: on the web game where it applied (HF, two
            # minutes), 311 tokens of pictures against 799 and a call of 363 ms against 367 in the middle: the
            # call has a floor the pictures do not set.
            montree = montree.copy()
            montree.thumbnail((VUE_VIVE28, VUE_VIVE28))
            self.statistiques["vues_vives28"] += 1
        vues = [montree]
        if self.deux_vues and self.vue_avant is not None and self.vue_avant[1] == self.cadre.image:
            petite = self.vue_avant[0].copy()
            petite.thumbnail((VUE_AVANT27, VUE_AVANT27))
            vues = [petite, montree]
            texte.append("The first, smaller screenshot is the screen at your previous reply; the last is NOW. Your commands:")
        else:
            texte.append("The screenshot is NOW. Your commands:")
        self.vue_avant = (vue, self.cadre.image)
        debut = perf_counter()
        try:
            reponse = self._demander_acteur(vues, "\n".join(texte), .35 if self.fige >= 2 or self._boucle() else 0., avant)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            return ""
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.statistiques["reponses"] += 1
        if marques:
            reponse, self.marques_nommees, inconnues = resoudre28(reponse, marques)
            self.statistiques["clics_marques28"] += len(self.marques_nommees)
            self.statistiques["marques_inconnues28"] += inconnues
        return reponse

    # ---- the coach ----
    def _espacer(self, t):
        """While the player is the one playing a live game, the coach rests in proportion to what its last
        call took: its calls share the engine with the player's. Never when the screen is stuck, new or a
        menu, never in turns mode, never while a controller plays (the player is then not called)."""
        if not self.routage or self.coach_fin_t is None or not self.conversation.tours:
            return False
        if self.tour or (self.pilotage is not None and self.pilotage.actif()):
            return False
        if self.fige >= 3 or self._boucle() or t-self.rupture_t < 2. or (
                self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.):
            return False
        return t-self.coach_fin_t < min(REPOS_MAX28, CHARGE28*self.coach_duree)

    def _routine(self, t, refus, audit, premier):
        """A turn on which the game goes as planned: nothing new on screen, nothing stuck, the score rising,
        no controller to write or to mend."""
        if not self.routage or audit or premier or self.tour or refus or self.conversation.tours < ROUTINE_DEBUT28:
            return False
        if self.fige >= 3 or self._boucle() or self.rupture_t >= (self.coach_t if self.coach_t is not None else -1e9):
            return False
        if self.etat_coach in MENU27 and t-self.etat_coach_t <= 20.:
            return False
        if self.pilotage is not None and (self.pilotage.veut_code() or self.pilotage.essai is not None):
            return False
        gain_hud = self.perception is not None and any(
            genre == "+SCORE" and t-quand <= ROUTINE_GAIN28 for quand, genre, *_ in self.perception.evenements)
        return gain_hud or self.journal27.progresse(t, ROUTINE_GAIN28)

    def _demander_coach(self, info, t, refus, cle, audit):
        if not audit and self._espacer(t):
            self.statistiques["coach28_reports"] += int(not self.reporte)
            self.reporte = True
            return
        self.reporte = False
        vues = self._vues_coach27(t)
        premier = not self.conversation.tours
        routine = self._routine(t, refus, audit, premier)
        texte = ([self._brief(info)] if premier else [])+[self._temps(info, t)]
        if premier and len(self.journal27):                  # a conversation started again mid-game
            texte.append(self.journal27.condense(t))
        if self.lectures:
            texte.append("Score readings so far: "+", ".join(f"{quand:.0f}s: {score}" for quand, score in self.lectures))
        cles = self.etalon.texte()
        if cles:
            texte.append(cles)
        texte.append("Recent inputs (oldest first"+("" if self.tour else "; in live mode they are what the fast player "
                     "or a controller sent, not your ACT, which runs only when the player is stuck")
                     + "):\n"+self._journal(8))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        transitions = self.echo.texte() if self.echo is not None else ""
        if transitions:
            texte.append(transitions)
        lecons = self.notes27.texte(t)
        if lecons and premier:
            texte.append("Notes after earlier failures:\n"+lecons)
        if self.tour:
            ligne = (f"MODE turns: only your ACT lines play ({self.tour_coups} moves so far); nothing else touched "
                     "the game since your last reply.")
            if self.tour_vif_avant >= TOUR_VIF27:
                ligne += (f" But with no input the screen kept changing by itself (up to {100*self.tour_vif_avant:.1f}% "
                          "a step): if things move on their own, the game is live.")
            texte.append(ligne)
        if self.pilotage is not None:
            texte.append(self.pilotage.brief(t))
        avant, self.avant_rupture = self.avant_rupture, None
        if avant is not None:
            rang = next((i for i, (quand, _) in enumerate(vues[:-1]) if abs(quand-avant[0]) <= .5), None)
            try:
                if rang is None:                             # not among the screenshots yet: put in its place
                    vue = self.cadre.vue(Image.open(io.BytesIO(avant[1])).convert("RGB"))
                    vues = sorted([*vues[:-1], (avant[0], vue)], key=lambda v: v[0])+[vues[-1]]
                    rang = next(i for i, (quand, _) in enumerate(vues) if quand == avant[0])
                texte.append(f"The screen changed completely at t={avant[2]:.0f}s (a game over, a new level or a "
                             f"menu?). Picture {rang+1} is the screen just before that, at t={avant[0]:.0f}s: check it "
                             "for what happened - what ended the run, or what was completed.")
            except Exception:
                pass
        ages = ", ".join(f"{t-quand:.0f} s ago" for quand, _ in vues[:-1])
        images = [vue for _, vue in vues]
        marques = self._marques_dues(t)
        if routine and not marques:                          # small pictures: fewer tokens for the engine to read
            images = [image.copy() for image in images]      # while the player waits for its own answer
            for image in images:
                image.thumbnail((ROUTINE_COTE28, ROUTINE_COTE28))
            self.statistiques["coach28_reduits"] += 1
        difference = image_diff27(images[-2], images[-1]) if len(images) >= 2 else None
        if marques:
            images[-1] = marquer28(images[-1], marques)
            texte.append(texte_marques28(marques)+" Mark numbers hold for this screenshot only: in PLAN name a button "
                         "by its label or its position.")
        if difference is not None:
            texte.append(f"Screenshots: {ages+', ' if ages else ''}and NOW, then a CHANGES picture: the pixels that "
                         "changed from the screenshot before NOW to NOW in their own colours, everything unchanged dark grey.")
            images.append(difference)
        else:
            texte.append(f"Screenshots: {ages+', ' if ages else ''}and NOW (last)."
                         + (" Nothing changed between the last two." if len(images) >= 2 else ""))
        effort = self.effort
        if audit:
            self.statistiques["audits27"] += 1
            self.statistiques["coach28_audits"] += 1
            effort = "xhigh"
            texte.append("AUDIT: the score has stopped rising. Here is what the game's journal says:\n"
                         + self.journal27.condense(t)+"\nWhat you have been doing does not work. Say in LEARNED what "
                         "the journal shows, then give a PLAN that is different from the last ones.")
        elif routine:
            self.statistiques["coach28_routines"] += 1
            if ROUTINE_NATIF28:
                effort = "low"
            else:
                texte.append(BREF28)
        elif self.routage:                                   # turns mode included: there the coach's reply is the
            self.statistiques["coach28_moyens"] += 1         # move itself and no player waits for the engine
        elif self.tour:                                      # without the routing, the efforts of Phase 27 as they
            effort = "low"                                   # were: a move of a turn game is asked quickly ...
        systeme = COACH27
        if self.pilotage is not None:
            systeme = self.pilotage.consigne(COACH27)
            if not self.routage and self.pilotage.veut_code():
                effort = "xhigh"                             # ... and a controller to write again is thought through
        if self.conversation.couper(self._brief(info)+"\n"+self.journal27.condense(t)+"\n(The earlier turns of this "
                                    "game were dropped to save memory; what they established is above.)"):
            self.statistiques["coach27_coupes"] += 1
        pensee = audit or self.sans_pensee <= 0             # an audit always thinks
        if not pensee:
            self.sans_pensee -= 1
            self.statistiques["coach27_directs"] += 1
        conversation, client, question = self.conversation, self.client, "\n".join(texte)

        def travail():
            reponse = client.converser(conversation, systeme, images, question, COACH_JETONS27, effort=effort,
                                       pensee=pensee)
            if marques:                                      # the marks of the picture it was shown
                reponse["texte"], nommees, inconnues = resoudre28(reponse["texte"], marques)
                reponse["marques28"] = (len(nommees), inconnues)
            return reponse

        self.demande_sur = (t, self.sur_ouverture)
        self.coach.lancer(self.partie, t, travail, cadre=self.cadre.ecran, reduit=self.reduit, audit=audit,
                          effort=effort, routine=routine)
        self.coach_t = t

    def _noter27(self, boite, t):
        nommees, inconnues = boite["reponse"].get("marques28", (0, 0))
        self.statistiques["clics_marques28"] += nommees
        self.statistiques["marques_inconnues28"] += inconnues
        etiquete = etiqueter28(boite["reponse"]["texte"])
        if etiquete != boite["reponse"]["texte"]:
            boite["reponse"]["texte"] = etiquete
            self.statistiques["codes_etiquetes28"] += 1
        jouait = self.modele_joue
        super()._noter27(boite, t)
        demande = self.demande_sur
        sur_demande = demande is not None and demande[0] == boite["t"] and demande[1]
        if self.etat_coach in MENU27 and self.etat_coach_t == t and boite["t"] < self.relu_joue_t:
            self.etat_coach_t = -1e9                         # asked before the fast player read the game as running
            self.statistiques["lectures_perimees28"] += 1    # again: a reading of the screen that was left
        elif (self.etat_coach in MENU27 and self.etat_coach_t == t
              and 0. <= boite["t"]-self.relu_joue_t <= RELIRE_DEMENTI_S28):
            self.relu_dementis += 1                          # asked just after it, and the coach still sees a menu
            self.statistiques["relectures_dementies28"] += 1
        if not self.avec_depart:
            return
        if self.modele_joue and not jouait and not sur_demande:
            # "playing", said of screenshots taken before the title came back (a game that ends every few
            # seconds: its restart is the start step's, and the controller never presses the start key):
            # this stay on the opening screen is not handed to the model on a reading of another screen
            self.modele_joue = False
            self.statistiques["lectures_perimees28"] += 1
        if (not self.ouverture_jeu and sur_demande and self.rupture_t <= boite["t"] and self.etat_coach_t == t
                and self.etat_coach.startswith("playing")):
            self.ouverture_jeu = "coach"                     # asked on the opening layout, read as a game in play

    # ---- what a run leaves ----
    def bilan28(self):
        p = self.perception
        return {**self.bilan27(),
                "phase28": {"perception": p.bilan() if p is not None else None, "etalon": self.etalon.bilan(),
                            "echo": self.echo.bilan() if self.echo is not None else None,
                            "souris": self.souris, "api": self.api,
                            "bras": {"etalon": self.avec_etalon, "marques": self.avec_marques,
                                     "routage": self.routage, "echo": self.avec_echo}}}

    def fermer(self, delai=2.):
        super().fermer(delai)
        if self.bac28 is not None:
            self.bac28.fermer()
        if self.perception is not None:
            self.perception.fermer(min(delai, 1.))
