"""Phase 29: the loop of 27-final, one proven brick at a time.

With none of its bricks, the agent of this file is 27-final request for request (a test holds it there): every
brick is a switch over that loop, measured on its own before it is kept.

Stage 1, the grid. The game takes a reply at the first point of its 200 ms grid after the reply arrives. Measured
on the engine of this phase (evaluation.calibration29) and on real games:

- the player's request of Phase 27 carries two pictures (1024 and 512 on their long side, 800 tokens of 2 000)
  and its replies took effect 600 ms after the frame they answer more than nine times in ten;
- one picture and the text that does not change from one reply to the next (the brief, the coach's notes, the
  lessons) written after the instructions, in the system message, bring the call under that grid step: on the
  engine alone, beside a coach-like request and beside one that reads 17 000 new tokens, the call of Phase 27
  lasted 445, 451 and 505 ms in the middle (611 to 694 at the ninth decile); with one picture of 768, the
  stable text in the system message and the grammar, 254, 274 and 289 ms (270 to 293 at the ninth decile);
- one reply of the player in six was no command at all (a sentence, the game's own text, the opening of a tool
  call): decoded under the grammar of the command language, none is, and the replies are shorter;
- the coach was started just before the player in the same decision, its request ahead of the player's in the
  engine: it is started when the player's reply is back;
- the coach's effort changed with the situation, and the engine then read the whole conversation again (the
  effort is written at the head of the prompt): it is asked at one effort for the whole game.

Stage 2, no dead time. Measured on the stage-1 duel (twenty web games, three minutes each, both arms alike): the
start step held 12 to 13 % of the game time and sent some 900 inputs after another decider's first input of the
game. It took a still game for its own opening screen (the layout it remembers never leaves), played ten
seconds of blind keys and clicks there, and again every time a panel closed over that layout; and the player,
told that the screen was frozen, was told to click a visible button.

- the start step plays once: one pass over the keys the controls name (and the clicks down the middle only
  when the controls tie a click to starting), then the model plays. It comes back in two cases only: the
  screen breaks and shows the opening layout again in a game whose opening an input did leave (a title screen
  after an end), or the coach reads a menu or an end, on a frame taken after the start step last played or on
  this layout while it has stayed on screen since;
- on a screen the coach reads as playing, the player is no longer told to click a visible button when the
  screen stands still;
- a screen the coach read as an end or a menu is remembered by its layout, with the input that was the last
  one sent before it left: the next time that layout shows, that input is played at once, before any model
  is asked (a few tries; a way out that fails twice is forgotten);
- a controller that a scene break took the hand from plays again by itself once the scene has broken again
  (the end screen has gone) and the game has moved for a moment; it waited for the coach's next reply;
- the loop's own code took 46 ms of a player's decision in the middle (70 at the 95th centile) on the 1600x1000
  frames of the duel, a third of it decoding at full size the first and the last frame of the decision to
  measure, on 96x54 cells, how much moved between them: they are decoded at an eighth of their size (the JPEG
  format allows it), which measures the same motion (0.00109 against 0.00108 on a test pair) in a third of the time.

- in turns mode a move waited for the coach's next reply: one move every 7.1 s in Phase 27, 9.3 s under one
  effort (the coach of Phase 27 thought less in turns; an effort that changes makes the engine read the
  conversation again), for 6 to 10 % of the game time spent waiting. The coach may now give its next moves,
  up to four commands: each is played once the screen has settled from the one before, and what is left is
  dropped if the scene breaks or the game refuses one.

The first duel of the stage (29-vif against 29-grille, twenty web games, one seed) said: the first input that is
not the start step's came after 1.0 s in the middle and 5.4 s at most (2.2 and 10.2; seven games of twenty at
ten seconds, none here), and the start step's share of the game time went from 14.3 to 9.8 %, not to nothing:
of its 352 s, 319 were stays after the first, 23 of them held to their ten seconds (a game whose opening
layout is the game itself never leaves it; one game lost half its score to them). Every stay is one pass
since. The way out of end screens was played 170 times, 94 of them in a puzzle where every click is a move,
and the time the coach read as a menu or an end barely moved (20.9 to 19.5 %); the controller's resume fired
once in twenty games. The calm alert changed nothing that could be measured: the player answered it with a
click three times in four (76 %), as it did the alert of Phase 27 (72 %). None of the three is in the arm of the
stage (29-zero); their switches stay, off. The light motion measure took ten milliseconds off the loop's code at
every decision (50 to 40 ms in the middle for a decision of the player, 70 to 60 at the 95th centile).

- writing a coach request (its screenshots framed and gridded, the picture of what changed, the journal's
  digest) took 110 to 160 ms of the decision's own thread, against 25 to 45 for a decision without one, once
  every twenty to thirty decisions - and the decision's action waited for it, even with the coach started
  after the player. It is written in a thread of its own once the action has gone back to the game; the
  next decision waits for that thread before it touches anything.

- on real frames of 1600x1000 (four web games replayed off line) reducing the player's picture to 768 was the
  largest single cost of its decision, 10.9 ms: halved first by whole pixels, then fitted, it takes 6.1 ms
  and the picture differs by 0.24 in 255 a value in the mean (two values in a thousand by more than 16).

- the one picture of stage 1 took from the player what its inputs do: in the bench game whose keys do not do
  what their names say, every arm of this phase scored nothing in every run (four seeds), where 27-final
  scored. The screen at the player's previous reply comes back, at half the side of the picture of NOW (a
  quarter of its tokens), with the sentence of Phase 27 that says which is which.

- one controller in seven that the coach wrote in the arms of this phase was lost (47 and 51 of some 325 over
  three seeds; 10 of 335 in 27-final): the code came in its python block after REFLECT, with no CODE field
  before it, and the field is what the reader looks for. A reply with no CODE field and a block that defines
  control(s) is read as if the field stood before the block.

The big jump. In the games this phase lost (autopsy of six of them, inputs replayed), the coach had understood
what to do and the fast player undid it: Restart clicked every two seconds where the coach said to wait for the
intro, a key held a second and a half where the coach asked for short presses, ten clicks a second in a game of
one well-timed jump, holds of random length where the coach was measuring the right one. The coach could take the
hand only with a click (turns mode needed a mouse input, the rule of the public notebooks this loop comes from).
It now takes it with any input, in any game where each input must be thought, timed or measured; its
instructions say so and ask for one change at a time. The fast player keeps every game that needs reactions.

That first version lost (one seed, -0.14 against 27-final; time without input 54 %): asked to take the hand
in every game where inputs must be measured, the coach took it in real-time games too (a tower defence played one
move every seven seconds scored 0 against 640), and its moves came every 7 to 14 seconds. Corrected: the
instruction of Phase 27 is kept (only the mouse rule goes), turns mode ends by itself once the screen has kept
moving with no input for three decisions after a move has been played out (the game is live), and the coach's moves in
turns mode are written without thinking (its plan comes from the conversation it already holds).

Stage 3, the controller under proof. On twenty web games, of 25 half-minutes a controller of the coach
dominated, 14 showed no rise of the score (the player: 13 of 34), while the coach's replies went on rewriting
its code; and a controller once took the hand from a player that was scoring.

- a controller that has played for a time without one of the coach's score readings being higher than the
  one before it gives the hand back, and the coach is told so with the readings;
- one that takes the hand from a player under which the score was rising has half that time to show a rise
  itself (a controller is not refused because the player scores: where the score rises by surviving, that
  would refuse every one of them);
- after two controllers stopped that way in a game, the coach is no longer offered to write one there.

Stage 3, the keys tried. In five of those twenty games the coach kept a wrong idea of the controls for a minute
or more (a key held where the game wanted a tap, a key of the brief never pressed), and no plan could be right
on top of it. While the score stalls, the loop itself sends, one every few seconds, the keys the controls name
that nobody has sent in this game yet - a tap, later a hold - in place of one call of the player, and the
player and the coach read what each did to the screen. Keys the controls tie to resetting, quitting, pausing or
help are never tried; the mouse is not (a click needs a place).

Nothing here knows a game.
"""
from __future__ import annotations

import io
import re
import threading
from time import perf_counter
from urllib.error import HTTPError

import numpy as np
from PIL import Image

from agent.phase21 import (BALAYAGE21, CANDIDAT21, GRILLE21, LETTRE21, MEME_ECRAN21, MOTS_TOUCHES21, OUVERTURE21, PATIENCE21,
                           PETIT21, RUPTURE21, Ecran21,
                           compiler21, ecrire21, lire21, quadriller21)
from agent.codepolicy27 import _BLOC27, _CODE27
from agent.phase27 import (ACTEUR27, ACTEUR_JETONS27, CHAMP27, COACH27, GAIN_RECENT27, MENU27, PENSEE27,
                           TOUR_MAX27,
                           VUE_AVANT27, AgentPhase27, lire27)
from agent.protocole import Action

COTE_AVANT29 = 384               # long side of the picture of the previous reply's screen, when the player gets it
COTE_ACTEUR29 = 768              # long side of the one picture the player gets (1024 and a second one in Phase 27):
                                 # as fast as 640 in the calibration, and nearly twice the pixels of 640
EFFORT29 = "medium"              # the coach's effort, the same from the first request of a game to the last
PRIORITE_ACTEUR29, PRIORITE_COACH29 = 20, 0      # for an engine that sorts its requests by priority
GRAMMAIRE_ECHECS29 = 2           # calls in a row that fail under a constraint (a timeout, a broken reply) before it
                                 # is dropped for the session; a refusal of the engine drops it at once
# The command language as the player is taught it, for an engine that decodes under a regular expression: one to
# eight commands joined by "; ", coordinates on the 0-999 grid, the keys the prompt names. Written with nothing
# but classes, groups, alternatives and "?" (what every grammar backend reads alike). No "type": letters are
# tapped, and a sentence must not be able to pass as text to type.
_N29 = "[0-9][0-9]?[0-9]?"
_MS29 = "[0-9][0-9]?[0-9]?[0-9]?"
_K29 = "(Arrow(Left|Right|Up|Down)|Space|Enter|Escape|Shift|Tab|Backspace|Control|[a-z0-9])"
_KS29 = _K29+("(\\+"+_K29+")?")*3
_C29 = ("(click "+_N29+" "+_N29+"|rclick "+_N29+" "+_N29+"|clicks "+_N29+" "+_N29+" [0-9][0-9]?|move "+_N29+" "+_N29+"( "+_MS29+")?"
        "|drag "+_N29+" "+_N29+" "+_N29+" "+_N29+"|scroll "+_N29+" "+_N29+" -?"+_N29
        + "|tap "+_K29+"( [0-9][0-9]?)?|hold "+_KS29+"( "+_MS29+")?"
        "|hold ("+_KS29+"\\+)?(Mouse|RMB) "+_N29+" "+_N29+"( "+_MS29+")?|wait "+_MS29+")")
GRAMMAIRE29 = _C29+("(; "+_C29+")?")*7
# Stage 2
CENTRE29 = "click 500 500"       # the one click of a first pass on an opening screen whose controls name no start
LU29 = 30.                       # seconds a state read by the coach stands (a menu to leave, a game that plays)
RETOUR29 = .5                    # a scene break this recent, and the opening layout again: a return to the title
CALME29 = ("The screen has not changed for {n} replies. The game may be slow or waiting for its own animation: "
           "keep to your coach's PLAN and try another input of the Controls; do not press restart, reset or menu buttons.")
FINS29 = 4                       # end and menu screens remembered in a game: the last ones the coach read
SORTIE_ESSAIS29 = 3              # times a remembered way out is played on one stay before the model is asked
SORTIE_RATES29 = 2               # stays it did not end before it is forgotten
REPRISE29 = 1.5                  # seconds of play after the scene broke again before a paused controller plays
PAUSES29 = ("handed back: scene break", "handed back: menu")
PLAN_MAX29 = 4                   # commands of one reply played in turns mode, one by one
ACT_TOUR27 = "ACT: one line of commands to run now (turns: your move, played once as written)"
ACT_PLAN29 = ("ACT: one line of commands to run now (turns: your next moves in order, up to four commands separated "
              "by \"; \": each is played once, when the screen has settled from the one before; the rest is dropped "
              "if the screen changes completely)")
assert ACT_TOUR27 in COACH27
TOUR27 = 'turns: nothing on screen changes until an input is made, each move counts, and moves are made with the mouse (puzzles with few or limited moves, board and card games, turn-based strategy, aiming between shots): then ONLY your ACT runs, once, exactly as written, and nothing else touches the game until your next reply, which comes as soon as the screen settles. In turns mode think each move through, take positions from the NOW screenshot, and check in LEARNED what your last ACT did. When unsure, say live.'
TOUR_LIBRE29 = 'turns: each input must be thought, timed or measured, and quick inputs of the fast player would spoil it: puzzles and board games, turn-based strategy, aiming between shots, setups and menus, games where one input decides (how long to hold, when to press, exactly where to click), slow games where a wrong click (restart, reset, a menu button) undoes the progress, and any game where the fast player keeps undoing your PLAN. Then ONLY your ACT runs, once, exactly as written - clicks, keys, holds with their duration, waits - and nothing else touches the game until your next reply, which comes as soon as the screen settles. In turns mode make each ACT an experiment: change one thing at a time (a hold 200 ms longer, a click 20 units lower), say in LEARNED what the last ACT did, and keep what worked. When the game needs fast reactions (dodging, shooting, steering, a runner), say live.'
assert TOUR27 in COACH27
# Stage 3
PREUVE_S29 = 40.                 # seconds a controller may play without the score the coach reads rising
PREUVE_LECTURES29 = 3            # score readings in that time, at least, to judge it
SANS_GAIN_MAX29 = 2              # controllers stopped for no gain in a game before no other is asked for
JOUEUR_GAGNE_S29 = 20.           # ... or this long (two readings) when it took over from a player that was scoring
ESSAI_CALME29 = 30.              # seconds without a higher score before the loop tries a key nobody sent
ESSAI_ECART29 = 5.               # seconds between two keys tried
ESSAI_DEBUT29 = 8.               # none before this game time: the game starts, the coach reads it once
ESSAI_TENUE29 = 500              # milliseconds of the hold tried after the tap
INTERDITS29 = re.compile(r"\b(reset|restart|quit|exit|pause|help|menu|mute|sound|music|full\s?screen|skip|game over)", re.I)
FLECHES29 = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
SENS29 = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}


def touches29(controles):
    """The keys a controls text gives to the game, in the order it names them: arrows (all four where it says
    "arrow keys" and names no direction), W A S D, the named keys, single capital letters. A sentence that
    speaks of resetting, quitting, pausing, help or a menu gives none."""
    touches = []
    for phrase in re.split(r"(?<=[.;:!?])\s+", str(controles or "")):
        if INTERDITS29.search(phrase):
            continue
        bas = phrase.lower()
        sens = [SENS29[m] for m in re.findall(r"\b(left|right|up|down)\b", bas)]
        if re.search(r"\barrows?\b|\bcursor keys\b", bas) or (sens and re.search(r"\bkeys?\b|\bpress", bas)):
            touches += sens or FLECHES29
        if re.search(r"\bwasd\b|\bw\W{0,3}a\W{0,3}s\W{0,3}d\b", bas):
            touches += ["w", "a", "s", "d"]
        touches += [touche for mot, touche in MOTS_TOUCHES21.items() if re.search(rf"\b{mot}\b", bas)]
        lettres = LETTRE21.findall(phrase)
        seules = [x for x in lettres if x not in "AI" or len(set(lettres)) > 1 or re.search(rf"\b(press|key)\s+{x}\b", phrase)]
        touches += [x.lower() for x in seules]
    return list(dict.fromkeys(touches))


def reduit_vite29(jpeg):
    """A frame as the 96x54 grey cells of the loop, decoded small: for a difference between two frames read the
    same way (not against cells made from a frame decoded whole)."""
    image = Image.open(io.BytesIO(jpeg))
    image.draft("L", (192, 108))
    return np.asarray(image.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32)/255.


class AgentPhase29(AgentPhase27):
    def __init__(self, client=None, *, pilotes=True, grammaire=False, requete=False, effort_constant=False,
                 coach_apres=False, priorite=False, ouverture=False, alerte=False, reprise=False, leger=False, preuve=False,
                 plans=False, essais=False, fond=False, rapide=False, effort=EFFORT29, avant=False,
                 code_libre=False, tours_libres=False, consigne_tours=False, tours_vifs=False):
        # the reply decoded under the command language, and the requests' priority: for the session, until an
        # engine refuses them
        self.grammaire_active, self.priorite_active = bool(grammaire), bool(priorite)
        self.contrainte_echecs = 0
        self.requete29 = bool(requete)                       # one picture, the stable text with the instructions
        self.effort_constant, self.coach_apres = bool(effort_constant), bool(coach_apres)
        self.coach_du = None                                 # the coach request of this decision, not started yet
        self.ouverture29, self.alerte29, self.reprise29 = bool(ouverture), bool(alerte), bool(reprise)
        self.leger29, self.preuve29, self.plans29 = bool(leger), bool(preuve), bool(plans)
        self.essais29 = bool(essais)
        self.fond29, self.fil_coach29 = bool(fond), None     # the coach's request written in a thread of its own
        self.rapide29 = bool(rapide)                         # the player's picture reduced in two steps
        if effort not in PENSEE27:
            raise ValueError("Unknown effort")
        self.effort29 = effort                               # the coach's one effort (Phase 27: low to xhigh by the moment)
        self.avant29, self.vue_avant29 = bool(avant), None   # the previous reply's screen shown small; (view, game area)
        self.code_libre29 = bool(code_libre)                 # a controller written without its CODE field is read
        self.tours_libres29 = bool(tours_libres)             # turns mode taken with any input, not only the mouse
        self.consigne_tours29 = bool(consigne_tours)         # the coach told to take it in every game of measured inputs
        self.tours_vifs29, self.tour_bouge29 = bool(tours_vifs), 0     # turns left when the game moves on its own;
                                                             # moves there without thinking
        self.au_joueur29 = False                             # the alerts being written are for the player
        super().__init__(client, pilotes=pilotes, bouclier=False, effort=self.effort29)
        self.statistiques.update({nom: 0 for nom in (
            "reponses_grammaire29", "contraintes_lachees29", "requetes29", "coachs_apres29", "efforts_tenus29",
            "departs29", "departs_retenus29", "alertes_calmes29", "fins_apprises29", "sorties_apprises29",
            "sorties_jouees29", "sorties_oubliees29", "reprises_pilote29", "pilotes_sans_gain29",
            "pilotes_apres_joueur29", "pilotes_refuses_fermes29", "codes_fermes29", "plans29", "coups_plan29",
            "plans_coupes29", "essais29", "codes_sans_champ29", "tours_clavier29",
            "tours_quittes29", "coups_directs29")})
        if self.effort_constant or self.priorite_active or self.plans29 or self.consigne_tours29:
            self._tenir_coach29()

    def _mouvement(self, obs):
        if not self.leger29:
            return super()._mouvement(obs)
        vues = list(getattr(obs, "frames", None) or ())
        if len(vues) < 2:
            return 0.
        try:
            premier, dernier = (reduit_vite29(v[1]) for v in (vues[0], vues[-1]))
        except Exception:
            return 0.
        return float(np.abs(dernier-premier).mean())

    # ---- a game ----
    def _nouvelle(self):
        super()._nouvelle()
        self.joue29 = False                                  # the first stay on the opening screen is over
        self.menu29 = False                                  # this stay of the start step plays every start input
        self.tenu_t29, self.etat_vu29 = -1e9, -1e9           # the start step's last decision; the frame of the
        self.arme_vu29 = -1e9                                # coach's last state, and of the one that last armed it
        self.vu_sur29, self.sur_depuis29 = False, 1e9        # the last frame showed the opening layout; since when
        self.fins29 = []                                     # screens the coach read as an end or a menu: layout, way out
        self.sur_fin29, self.fin_envoi29, self.fin_pas29 = None, None, 0     # the one on screen, the last input sent on
        self.rejoue29 = None                                 # it, decisions spent on its way out. A way out to send
        self.ecran29, self.ecran_coach29 = None, None        # this decision's layout; the one a coach request carried
        self.pause29, self.pause_t29 = None, 1e9             # the controller's pause seen last, and when it began
        self.sans_gain29, self.code_ferme29 = 0, False       # controllers stopped for no gain; no other is asked for
        self.pilote_jouait29, self.pilote_depuis29, self.pilote_fin29 = False, 0., -1e9
        self.joueur_gagnait29 = False                        # the score was rising under the player when it took over
        self.plan29 = []                                     # turns mode: the coach's moves still to play
        self.envoyes29, self.essais_faits29 = set(), {}      # (tap or hold, key) sent in this game; command tried -> change
        self.essai_t29, self.essai29 = -1e9, None            # last key tried: when, and its command at this decision
        self.vue_avant29 = None
        if self.preuve29 and self.pilotage is not None:
            self._tenir_pilotage29()

    def _noter27(self, boite, t):
        if self.code_libre29:
            texte = boite["reponse"]["texte"]
            bloc = _BLOC27.search(texte or "")
            if bloc and "def control" in bloc.group(1) and not _CODE27.search(texte):
                boite = {**boite, "reponse": {**boite["reponse"], "texte": texte[:bloc.start()]+"CODE:\n"+texte[bloc.start():]}}
                self.statistiques["codes_sans_champ29"] += 1
        avant = self.etat_coach_t
        super()._noter27(boite, t)
        if self.etat_coach_t != avant:                       # a state was read: on the frame the request carried
            self.etat_vu29 = boite["t"]
        if self.reprise29:
            self._apprendre_fin29(boite)
        if self.plans29:                                     # turns: the first command now, the next ones after it
            self.plan29 = []
            if self.tour and self.tour_ops and len(self.tour_ops) > 1:
                self.plan29, self.tour_ops = list(self.tour_ops[1:PLAN_MAX29]), self.tour_ops[:1]
                self.statistiques["plans29"] += 1

    def _conseiller(self, info, t, delta, refus, cle):
        if self.tours_vifs29:
            pose = self.tour and self.tour_ops is None and self.tour_fin is not None and t >= self.tour_fin
            self.tour_bouge29 = self.tour_bouge29+1 if pose and self.tour_calme == 0 else 0     # (the frame moved)
            if self.tour_bouge29 >= 3:                       # nothing was sent and the screen keeps moving: live
                self.tour_bouge29, self.plan29 = 0, []
                self._quitter_tours(t, "the game moves on its own")
                self.statistiques["tours_quittes29"] += 1
        if self.plan29:
            if not self.tour or delta > RUPTURE21 or refus:  # the scene broke: the coach looks before anything else
                self.plan29 = []
                self.statistiques["plans_coupes29"] += 1
            elif (self.tour_ops is None and self.tour_fin is not None and t >= self.tour_fin
                    and (self.tour_calme >= 3 or t >= self.tour_fin+TOUR_MAX27)):
                self.tour_ops, self.tour_t = [self.plan29.pop(0)], t        # (where Phase 27 asked the coach again)
                self.statistiques["coups_plan29"] += 1
        return super()._conseiller(info, t, delta, refus, cle)

    def _demander_coach(self, info, t, refus, cle, audit):
        if self.tours_vifs29 and self.tour and not audit and self.sans_pensee <= 0:
            self.sans_pensee = 1                             # this request without thinking (Phase 27's own switch)
            self.statistiques["coups_directs29"] += 1
        self.ecran_coach29 = (t, None)                       # the layout of the frame this request shows as NOW: read
        if not self.coach_apres:                             # by the start step, later in this decision
            return super()._demander_coach(info, t, refus, cle, audit)
        self.coach_du = (info, t, refus, cle, audit)         # started in step(), once this decision's action is known

    # ---- end screens: the way out that worked plays again ----
    def _apprendre_fin29(self, boite):
        """A reply that reads its frame as an end or a menu (whatever happened since): that frame's layout is
        remembered, unless it is the opening's (the start step has that one) or one already known."""
        etats = [valeur.strip().lower() for nom, valeur in CHAMP27.findall(boite["reponse"]["texte"]) if nom.upper() == "STATE"]
        vue = self.ecran_coach29
        if not etats or not etats[0].startswith(MENU27) or vue is None or vue[0] != boite["t"] or vue[1] is None:
            return
        ecran = vue[1]
        if not ecran.lisible() or (self.ouverture is not None and ecran.montre(self.ouverture) >= MEME_ECRAN21):
            return
        if any(ecran.montre(f["ecran"]) >= MEME_ECRAN21 and f["ecran"].montre(ecran) >= MEME_ECRAN21 for f in self.fins29):
            return
        self.fins29 = (self.fins29+[{"ecran": ecran, "sortie": None, "rates": 0}])[-FINS29:]
        self.statistiques["fins_apprises29"] += 1

    def _sortir29(self, ecran, t, libre):
        """This decision on a remembered end screen: what it learns when the screen has just left, and its way
        out to play ([] to let it act) while `libre` (no start step), else None."""
        fin = next((f for f in reversed(self.fins29) if ecran.montre(f["ecran"]) >= MEME_ECRAN21), None)
        avant, self.sur_fin29 = self.sur_fin29, fin
        if avant is not None and fin is not avant:
            if self.fin_envoi29 is not None and avant["sortie"] != self.fin_envoi29:
                avant["sortie"], avant["rates"] = self.fin_envoi29, 0      # the last input sent before it left
                self.statistiques["sorties_apprises29"] += 1
            elif self.fin_envoi29 is not None:
                avant["rates"] = 0
        if fin is not avant:
            self.fin_envoi29, self.fin_pas29 = None, 0
        if fin is None or fin["sortie"] is None or not libre:
            return None
        self.fin_pas29 += 1
        if self.fin_pas29 > SORTIE_ESSAIS29*CANDIDAT21:
            if self.fin_pas29 == SORTIE_ESSAIS29*CANDIDAT21+1:
                fin["rates"] += 1
                if fin["rates"] >= SORTIE_RATES29:           # it does not leave this screen (any more)
                    fin["sortie"] = None
                    self.statistiques["sorties_oubliees29"] += 1
            return None
        commande, cadre = fin["sortie"]
        self.rejoue29 = (cadre,)
        if (self.fin_pas29-1) % CANDIDAT21:
            return []
        self.statistiques["sorties_jouees29"] += 1
        return lire27(commande)

    def _hors_journal(self, ops, largeur, hauteur):
        if self.rejoue29 is None:
            return super()._hors_journal(ops, largeur, hauteur)
        (cadre,), self.rejoue29 = self.rejoue29, None
        if not ops:
            return Action("skip", {}, {"phase21": "reprise"})
        # an input the player or a controller sent is on the game area the loop framed; a start input, on the frame
        action, _, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, self.cadre.ecran if cadre else None,
                                              self.sequence)
        self.dernier_outil = action.tool
        action.meta["phase21"] = f"reprise: {ecrire21(ops)}"[:200]
        return action

    def _suivre_envoi29(self, action):
        """After a decision: the input it sent, if it was sent on a remembered end screen."""
        if self.sur_fin29 is None or action.tool == "skip":
            return
        mode, _, commande = str(action.meta.get("phase21", "")).partition(": ")
        if not commande or not lire27(commande):
            return
        ancienne = self.sur_fin29["sortie"]
        self.fin_envoi29 = (commande, mode != "depart") if mode != "reprise" or ancienne is None else ancienne

    # ---- a controller the scene took the hand from ----
    def _reprendre29(self, t, libre):
        """The controller that a scene break (or a menu) paused plays again, without the coach's word, when the
        scene has broken again since and held for a moment, and nothing says menu: no opening or end layout on
        screen, no menu read by the coach on a frame of this scene. (On a screen that stands still the
        controller's own guard hands back within two seconds, and then it waits for the coach as before.)"""
        p = self.pilotage
        if p is None:
            return
        pause = (p.pause, p.compte["arrets"]) if p.source is not None and not p.joue else None
        if pause != self.pause29:
            self.pause29, self.pause_t29 = pause, t
        if not libre or pause is None or p.essai is not None or not p.pause.startswith(PAUSES29):
            return
        if not (self.rupture_t > self.pause_t29 and t-self.rupture_t >= REPRISE29):
            return
        if self.vu_sur29 or self.sur_fin29 is not None or (
                self.etat_coach in MENU27 and self.etat_vu29 >= self.rupture_t and t-self.etat_coach_t <= LU29):
            return
        p.joue, p.immobile, p.erreurs = True, 0, 0
        p.compte["reprises_seules"] += 1
        p._evenement(t, "controller resumed: the game plays again")
        self.statistiques["reprises_pilote29"] += 1

    # ---- the start step: once a game, and again only on a return to its opening screen ----
    def _candidats29(self):
        """The start inputs of this stay, each played once. On a return (a title screen after an end, a menu
        the coach read): all of them, what worked before first. On the first pass of a game: the keys the
        controls name, then the clicks down the middle when the controls tie a click to starting, one click at
        the centre when they name no start at all."""
        tous = list(dict.fromkeys(c for c in (self.a_marche, *self.candidats) if c))
        if self.menu29:
            return tous
        clics = [c for c in self.candidats if c.startswith("click")]
        colonne = len(BALAYAGE21)//3
        return [c for c in tous if not c.startswith("click")]+(
            clics[:colonne] if len(clics) > colonne else [CENTRE29] if clics else [])

    # ---- turns mode, with any input ----
    def _mode(self, champs, ops, t):
        """Phase 27's rule without the mouse: turns mode is taken with any input the coach writes (keys, holds,
        waits, clicks); still refused while a controller plays or while the score rises under the fast player."""
        if not self.tours_libres29:
            return super()._mode(champs, ops, t)
        mots = re.sub(r"[^a-z]", " ", champs.get("MODE", "").lower()).split()
        self.tour_vif_avant, self.tour_vif = self.tour_vif, 0.
        veut = bool(mots) and mots[0].startswith("turn") and bool(ops)
        if veut and not (self.pilotage is not None and self.pilotage.actif()) and not (
                not self.tour and self.journal27.progresse(t, GAIN_RECENT27)):
            if not self.tour:
                self.statistiques["tours27"] += 1
            if not any(o.nom in ("clic", "clics", "glisser") or (o.nom == "tenir" and o.boutons) for o in ops):
                self.statistiques["tours_clavier29"] += 1
            self.tour, self.tour_ops, self.tour_fin, self.tour_t = True, ops, None, t
            self.conseil = None
        else:
            if veut:
                self.statistiques["tours_refuses27"] += 1
            if self.tour:
                self._quitter_tours(t, "coach says live")

    # ---- a controller under proof ----
    def _tenir_pilotage29(self):
        """This game's controllers, as the coach sends them: none is started once two were stopped for no gain
        (and the coach's instructions then no longer offer the CODE field)."""
        agent, p = self, self.pilotage
        recevoir, consigne = p.recevoir, p.consigne

        def recu(code, t):
            if code not in ("keep", "none") and agent.code_ferme29:
                agent.statistiques["pilotes_refuses_fermes29"] += 1
                return p._refuser(t, "not started: two controllers played in this game without any gain of score. "
                                     "Give PLAN and ACT to the player", "refuses_fermes")
            return recevoir(code, t)
        p.recevoir = recu
        p.consigne = lambda systeme: systeme if agent.code_ferme29 else consigne(systeme)

    def _hausses29(self, depuis):
        """Times of the coach's score readings since `depuis` that were higher than the reading before them,
        and those readings."""
        lus = self.journal27.scores()
        recents = [(q, v) for q, v in lus if q >= depuis]
        avant = [v for q, v in lus if q < depuis][-1:]
        precedents = (avant or [v for _, v in recents[:1]])+[v for _, v in recents[:-1]]
        return [q for (q, v), a in zip(recents, precedents) if v > a], recents

    def _prouver29(self, t):
        """Every decision: the controller that plays has had its time (PREUVE_S29 seconds; JOUEUR_GAGNE_S29 when
        the score was rising under the player it took over from), the coach read the score often enough in it,
        and no reading was higher than the one before it: the hand goes back, for good."""
        p = self.pilotage
        if p is None:
            return
        if p.joue and not self.pilote_jouait29:
            self.joueur_gagnait29 = (t-self.pilote_fin29 >= JOUEUR_GAGNE_S29
                                     and bool(self._hausses29(t-JOUEUR_GAGNE_S29)[0]))
            self.pilote_depuis29 = t
        elif self.pilote_jouait29 and not p.joue:
            self.pilote_fin29 = t
        self.pilote_jouait29 = p.joue
        delai, lectures = (JOUEUR_GAGNE_S29, PREUVE_LECTURES29-1) if self.joueur_gagnait29 else (PREUVE_S29, PREUVE_LECTURES29)
        if not p.joue or t-self.pilote_depuis29 < delai:
            return
        hausses, lus = self._hausses29(max(self.pilote_depuis29, t-delai))
        if hausses:
            self.joueur_gagnait29 = False                    # it scores too: judged as any other from now on
            return
        if len(lus) < lectures:
            return
        p.note = (f"stopped: it played {t-self.pilote_depuis29:.0f} s and the score did not rise (read "
                  + ", ".join(f"{v:g}" for _, v in lus[-4:])+")"
                  + (", while it was rising under the player before" if self.joueur_gagnait29 else "")
                  + ". Another idea, or PLAN and ACT for the player")
        p._arreter(t, "handed back: no gain of score", oublier=True)
        p.essai = None
        self.statistiques["pilotes_apres_joueur29"] += int(self.joueur_gagnait29)
        self.pilote_jouait29, self.pilote_fin29, self.joueur_gagnait29 = False, t, False
        self.statistiques["pilotes_sans_gain29"] += 1
        self.sans_gain29 += 1
        if self.sans_gain29 >= SANS_GAIN_MAX29 and not self.code_ferme29:
            self.code_ferme29 = True
            self.statistiques["codes_fermes29"] += 1

    def _depart(self, image, t):
        if self.preuve29:
            self._prouver29(t)
        self.ecran29 = ecran = Ecran21(image) if self.ouverture29 or self.reprise29 else None
        depart = self._depart29(ecran, t) if self.ouverture29 else super()._depart(image, t)
        if not self.reprise29:
            return depart
        if self.ecran_coach29 == (t, None):
            self.ecran_coach29 = (t, ecran)
        if not self.ouverture29:                             # (the start step of Phase 21 keeps this to itself)
            self.vu_sur29 = self.sur_ouverture
        sortie = self._sortir29(ecran, t, depart is None)
        self._reprendre29(t, depart is None and sortie is None)
        return depart if depart is not None else sortie

    def _depart29(self, ecran, t):
        if self.ouverture is None and t <= OUVERTURE21 and ecran.lisible():
            self.ouverture = ecran
        sur = self.ouverture is not None and ecran.montre(self.ouverture) >= MEME_ECRAN21
        revenu, self.vu_sur29 = sur and not self.vu_sur29, sur
        if revenu:
            self.sur_depuis29 = t
        if self.sur_ouverture and self.modele_joue:          # (the coach read a game that plays: the stay is over)
            self.joue29 = True
        if not sur:
            if self.sur_ouverture:
                self.statistiques["sorties_depart21"] += 1
                if not self.modele_joue:
                    self.a_marche = self.dernier_candidat    # the opening is a screen that this input leaves
                self.joue29 = True
            self.sur_ouverture = False
        elif not self.sur_ouverture or self.modele_joue:
            # the layout of the opening alone does not bring the start step back: a still game shows it for minutes.
            # A menu read by the coach does, once: on a frame taken after the start step last played, or on this
            # very layout, on screen without a break since that frame
            lu = (self.etat_coach in MENU27 and t-self.etat_coach_t <= LU29 and self.etat_vu29 != self.arme_vu29
                  and (self.etat_vu29 > self.tenu_t29 or self.sur_depuis29 <= self.etat_vu29))
            retour = revenu and self.a_marche is not None and t-self.rupture_t <= RETOUR29
            if not self.joue29 or lu or retour:
                self.menu29 = self.joue29
                if lu:
                    self.arme_vu29 = self.etat_vu29
                self.sur_ouverture, self.modele_joue = True, False
                self.ouverture_t, self.candidat_i = t, 0
                self.statistiques["departs29"] += 1
        tient = self.sur_ouverture and not self.modele_joue
        ordre = self._candidats29() if tient else []
        if tient and (not ordre or t-self.ouverture_t >= PATIENCE21 or (
                self.candidat_i >= len(ordre) and not self.pas % CANDIDAT21)):
            self.modele_joue, tient = True, False            # one pass a stay, and never longer than Phase 21's
        if not tient:
            if self.sur_ouverture or t > OUVERTURE21:
                self.joue29 = True
            self.statistiques["departs_retenus29"] += int(sur and not self.sur_ouverture)
            self.etat_semantique = "PLAYING"
            return None
        self.tenu_t29 = t
        self.etat_semantique = "MENU"
        self.statistiques["depart21"] += 1
        if self.pas % CANDIDAT21:
            return []
        self.dernier_candidat = ordre[self.candidat_i % len(ordre)]
        self.candidat_i += 1
        return lire21(self.dernier_candidat)

    # ---- what the player is told of a still screen ----
    def _alertes(self, refus, cle):
        alertes = self._alertes29(refus, cle)
        dits = self._essais_dits29() if self.essais29 else ""
        return "\n".join(x for x in (alertes, dits) if x)

    def _alertes29(self, refus, cle):
        alertes = super()._alertes(refus, cle)
        if not (self.alerte29 and self.au_joueur29 and self.fige >= 3 and self.etat_coach.startswith("playing")
                and self.dernier_t-self.etat_coach_t <= LU29):
            return alertes
        lignes = alertes.split("\n")
        for i, ligne in enumerate(lignes):
            if ligne.startswith("The screen has not changed for "):
                lignes[i] = CALME29.replace("{n}", str(self.fige))
                self.statistiques["alertes_calmes29"] += 1
        return "\n".join(lignes)

    # ---- the coach: one effort, its request after the player's ----
    def _tenir_coach29(self):
        """The coach's calls are asked at one effort whatever the loop says (a controller to write again, a turn
        game, an audit); and every request carries its priority for an engine that sorts by it, the player's
        above the coach's. An engine that refuses the field is asked again without it at once, and for the rest
        of the session."""
        agent, client = self, self.client
        converser, poster = client.converser, client._poster

        def tenu(conversation, systeme, images, texte, jetons, *, effort="medium", **autres):
            if agent.effort_constant and effort != agent.effort29:
                effort = agent.effort29
                agent.statistiques["efforts_tenus29"] += 1
            if agent.plans29:
                systeme = systeme.replace(ACT_TOUR27, ACT_PLAN29)
            if agent.consigne_tours29:
                systeme = systeme.replace(TOUR27, TOUR_LIBRE29)
            return converser(conversation, systeme, images, texte, jetons, effort=effort, **autres)

        def avec_priorite(corps, delai, role):
            if not agent.priorite_active:
                return poster(corps, delai, role)
            try:
                return poster({**corps, "priority": PRIORITE_COACH29 if role == "coach" else PRIORITE_ACTEUR29}, delai, role)
            except HTTPError as erreur:
                if not 400 <= erreur.code < 600:
                    raise
                agent.priorite_active = False
                agent.statistiques["contraintes_lachees29"] += 1
                agent.erreurs_vlm = (agent.erreurs_vlm+[f"priority dropped: HTTPError: {erreur}"[:160]])[-12:]
            return poster(corps, delai, role)
        client.converser, client._poster = tenu, avec_priorite

    # ---- keys nobody has sent yet ----
    def _noter_envoi29(self, commande):
        for morceau in str(commande).split(";"):
            mots = morceau.split()
            if len(mots) >= 2 and mots[0] in ("tap", "hold"):
                self.envoyes29.update((mots[0], k) for k in mots[1].split("+") if k not in ("Mouse", "RMB"))

    def _essai29(self, info, t):
        """The command of a key of the controls never sent in this game (taps first, then holds), when the game
        is live, its score has stalled and the last try is some seconds old; else None."""
        if (t < ESSAI_DEBUT29 or t-self.essai_t29 < ESSAI_ECART29 or self.tour
                or (self.etat_coach in MENU27 and t-self.etat_coach_t <= LU29)
                or not self.journal27.stagne(t, ESSAI_CALME29)):
            return None
        touches = touches29(info.get("controls", ""))
        for forme in ("tap", "hold"):
            for touche in touches:
                if (forme, touche) not in self.envoyes29:
                    return f"tap {touche}" if forme == "tap" else f"hold {touche} {ESSAI_TENUE29}"
        return None

    def _clore(self, entree):
        super()._clore(entree)
        if entree is not None and entree.get("essai29") and entree["change"] is not None:
            self.essais_faits29[entree["cmd"]] = entree["actif"]

    def _essais_dits29(self):
        """What the keys tried by the loop did, for the player and the coach; '' when none was."""
        if not self.essais_faits29:
            return ""
        return ("Keys the loop tried on its own while the score stalled (how much of the screen changed while each "
                "ran): "+", ".join(f"{cmd} {100*change:.1f}%" for cmd, change in list(self.essais_faits29.items())[-8:]))

    def _attendre_coach29(self):
        """The coach request of the decision before is written (and started) before anything else is touched."""
        fil, self.fil_coach29 = self.fil_coach29, None
        if fil is not None:
            fil.join()

    def _ecrire_coach29(self, du):
        try:
            super()._demander_coach(*du)
            self.statistiques["coachs_apres29"] += 1
        except Exception as erreur:
            self.erreurs_vlm = (self.erreurs_vlm+[f"coach request: {type(erreur).__name__}: {erreur}"[:160]])[-12:]

    def fermer(self, delai=2.):
        self._attendre_coach29()
        super().fermer(delai)

    def step(self, obs, tools):
        self._attendre_coach29()
        self.essai29 = None
        action = super().step(obs, tools)
        if self.essais29:
            note = str(action.meta.get("phase21", ""))
            if self.essai29 is not None and note == f"acteur: {self.essai29}" and self.suivant is not None:
                action.meta["phase21"] = "essai: "+self.essai29          # the loop's own input, not a reply of the player
                self.suivant["essai29"] = True
                self.statistiques["essais29"] += 1
                self.statistiques["macros_strictes"] -= 1
            if action.tool != "skip":
                self._noter_envoi29(note.partition(": ")[2])
        if self.reprise29:
            self._suivre_envoi29(action)
        if self.coach_du is not None:
            du, self.coach_du = self.coach_du, None
            if self.coach.libre(self.partie):
                if self.fond29:                              # after this action has gone back to the game
                    self.fil_coach29 = threading.Thread(target=self._ecrire_coach29, args=(du,), daemon=True)
                    self.fil_coach29.start()
                else:
                    super()._demander_coach(*du)
                    self.statistiques["coachs_apres29"] += 1
        return action

    # ---- the player ----
    def _vue29(self, image):
        """What the player sees: the game area, enlarged when small, COTE_ACTEUR29 on its long side, the grid on
        top (drawn at that size: its labels stay as large as in Phase 27)."""
        cadre = self.cadre
        vue = image.crop(cadre.image) if cadre.image else image.copy()
        cote = max(vue.size)
        if cote < PETIT21:
            k = min(3, -(-PETIT21//cote))
            vue = vue.resize((vue.size[0]*k, vue.size[1]*k), Image.NEAREST)
        vue.thumbnail((COTE_ACTEUR29, COTE_ACTEUR29), reducing_gap=1. if self.rapide29 else 2.)      # (2: the library's own)
        return quadriller21(vue) if GRILLE21 else vue

    def _poster_acteur29(self, corps):
        client = self.client
        choix, _ = client._poster(corps, 15, "actor")
        message = choix.get("message") or {}
        sortie = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", sortie).strip()

    def _demander_acteur29(self, systeme, vues, texte, temperature):
        """The player's reply. Under the grammar the engine itself holds it to the command language. An engine
        that refuses the constraint is asked again without it at once, and for the rest of the session; two
        calls in a row that fail under it drop it too."""
        client = self.client
        corps = {"model": client.modele, "max_tokens": ACTEUR_JETONS27, "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True, "stop": ["\n"],
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": [*map(client._image, vues), {"type": "text", "text": texte}]}]}
        corps.update(client.echantillon)
        contraint = dict(corps)
        if not self.grammaire_active:
            return self._poster_acteur29(corps)
        contraint["regex"] = GRAMMAIRE29
        try:
            reponse = self._poster_acteur29(contraint)
            self.contrainte_echecs = 0
            self.statistiques["reponses_grammaire29"] += 1
            return reponse
        except Exception as erreur:
            self.contrainte_echecs += 1
            if not (isinstance(erreur, HTTPError) and 400 <= erreur.code < 600) and self.contrainte_echecs < GRAMMAIRE_ECHECS29:
                raise
            self.grammaire_active = False
            self.statistiques["contraintes_lachees29"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"grammar dropped: {type(erreur).__name__}: {erreur}"[:160]])[-12:]
        return self._poster_acteur29(corps)

    def _acteur(self, image, info, t, refus, cle):
        if self.essais29:
            self.essai29 = self._essai29(info, t)
            if self.essai29 is not None:                     # in place of this call of the player
                self.essai_t29 = t
                return self.essai29
        self.au_joueur29 = True
        try:
            return self._acteur29(image, info, t, refus, cle)
        finally:
            self.au_joueur29 = False

    def _acteur29(self, image, info, t, refus, cle):
        if not (self.requete29 or self.grammaire_active):
            return super()._acteur(image, info, t, refus, cle)
        stable = [self._brief(info)]
        if self.notes:
            stable.append("NOTES from your coach:\n"+self.notes)
        lecons = self.notes27.texte(t)
        if lecons:
            stable.append("LESSONS from earlier failures in this game:\n"+lecons)
        mobile = [self._temps(info, t), "Recent inputs (oldest first):\n"+self._journal(4)]
        alertes = self._alertes(refus, cle)
        if alertes:
            mobile.append("WARNING: "+alertes)
        if self.requete29:
            # one picture, at the player's size; what is stable goes after the instructions, in the system message
            vue = self._vue29(image)
            vues = [vue]
            if self.avant29 and self.vue_avant29 is not None and self.vue_avant29[1] == self.cadre.image:
                petite = self.vue_avant29[0].copy()
                petite.thumbnail((COTE_AVANT29, COTE_AVANT29))
                vues = [petite, vue]
                mobile.append("The first, smaller screenshot is the screen at your previous reply; the last is NOW. Your commands:")
            else:
                mobile.append("The screenshot is NOW. Your commands:")
            self.vue_avant29 = (vue, self.cadre.image)
            systeme, texte = ACTEUR27+"\n\nTHIS GAME:\n"+"\n".join(stable), "\n".join(mobile)
            self.statistiques["requetes29"] += 1
        else:
            # the request of Phase 27 as it is (two pictures, one text), under the grammar alone
            vue = self.cadre.vue(image)
            vues = [vue]
            if self.deux_vues and self.vue_avant is not None and self.vue_avant[1] == self.cadre.image:
                petite = self.vue_avant[0].copy()
                petite.thumbnail((VUE_AVANT27, VUE_AVANT27))
                vues = [petite, vue]
                mobile.append("The first, smaller screenshot is the screen at your previous reply; the last is NOW. Your commands:")
            else:
                mobile.append("The screenshot is NOW. Your commands:")
            self.vue_avant = (vue, self.cadre.image)
            systeme = ACTEUR27
            texte = "\n".join([stable[0], mobile[0], *stable[1:], *mobile[1:]])
        debut = perf_counter()
        try:
            reponse = self._demander_acteur29(systeme, vues, texte, .35 if self.fige >= 2 or self._boucle() else 0.)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            return ""
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.statistiques["reponses"] += 1
        return reponse

