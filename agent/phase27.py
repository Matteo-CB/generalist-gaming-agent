"""Phase 27: the plain loop of Phase 21, a coach that thinks and remembers, and nothing in the model's way.

The player is Phase 21's: a screenshot of the game area, one line of commands, greedy decoding. What changes is
around it:

- the coach thinks before it answers and keeps one conversation per game, its own reasoning included, so it
  builds on what it worked out instead of starting over; it is shown the pixels that changed and the frame
  just before a scene break; after a failure it writes one line (cause, change) that stays in every prompt;
- every fact of the game goes to an append-only journal (agent.prolong27); a game whose score has stopped
  rising is audited from that journal at a quarter, a half and three quarters of its time;
- the coach may take a turn-based game move by move (turns mode), and its command may play when the player is
  stuck, behind a guard that ignores advice that is old, written for another screen, known to do nothing, or
  not needed because the score is rising;
- a game proven to be a tile world is handed to the Phase 26B agent, whose exact solvers were measured there;
  it is taken back when the tile walk stops acting;
- in the full arm the coach may write a controller that plays between its replies (agent.codepolicy27), and a
  shield vetoes a step into what killed before (agent.reflex27).

The design follows what the competition's public notebooks measured on the leaderboard (the stateful thinking
coach, the change picture, the frame before a game over, the note after a failure, turns mode, the guarded
coach command). The code is this project's own. Nothing here knows a game.
"""
from __future__ import annotations

import io
import json
import re
import threading
from collections import Counter, deque
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from agent.codepolicy27 import Bac27, Pilotage27, source27
from agent.grille26 import Monde26b, trame_fft26b
from agent.phase21 import (ACTEUR21, COACH_ECART21, COACH_MIN21, COMMANDES21, FIGE21, MODELE21, RUPTURE21,
                           SONDER21, SONDES21, URL21, AgentPhase21, Client21, candidats21, cle21, ecrire21, lire21,
                           reduit21)
from agent.phase26 import Client26
from agent.phase26b import AgentPhase26B
from agent.prolong27 import (F_ACTION27, F_COACH27, F_ECHEC27, F_ERREUR27, F_GRILLE27, F_NOTE27, F_PILOTE27,
                             F_RUPTURE27, F_SCORE27, F_TOUR27, F_VAIN27, Audit27, Journal27, Notes27,
                             garde_coach27, image_diff27, nombre27)
from agent.protocole import Action
from agent.reflex27 import Bouclier27

ACTEUR_JETONS27 = 96             # a whole program fits: no reply is cut by its budget
COACH_JETONS27 = 700             # the coach's answer, after its thinking
PENSEE27 = {"low": 1500, "medium": 3000, "xhigh": 6000}      # room for the thinking: the effort bounds it, not this
COACH_PERIME27 = 75.             # a thinking reply takes seconds: it is dropped only past this game time
COACH_VIF27 = 6.                 # coach period while its controller plays
CONVO_COUPE27 = 44000            # tokens of the last coach call past which the conversation is cut back
CONVO_GARDE27 = 3                # exchanges kept by a cut
NOTE27 = 450                     # characters kept of each coach line in the player's notes
VUE_AVANT27 = 512                # long side of the previous frame shown beside the current one
SONDES_LIBRES27 = 15.            # scripted probes of a frozen screen are free this long into a game
TOUR_POSE27 = 1.2                # turns mode: after the coach's move has played, wait this long, then for a
TOUR_MAX27 = 4.                  # still screen (three decisions) or this much longer, before asking again
TOUR_CALME27 = 3.                # motion later than this after a move, with no input, means the game is live
TOUR_VIF27 = .008
GAIN_RECENT27 = 20.              # a score that rose within this many seconds: the player needs no coach move
GRILLE_ESSAIS27 = 8              # frames looked at for a lattice, per game
GRILLE_ACCORD27 = .1             # two lattices agree when their pitches differ by less than this share
GRILLE_TRAIT27 = 14              # grey levels across a lattice line that make an edge of it
GRILLE_ESSAI_S27 = 12.           # seconds the tile agent gets to find the player: a thing one key press moved by
GRILLE_PAS27 = 1                 # exactly one tile, then walked one more tile on a planned step
GRILLE_OISIVE27 = 25.            # seconds without a step of the tile walk after which the game is taken back
GRILLE_SUR27 = 3                 # tiles walked from which that patience applies; before, the trial's applies
                                 # (measured: a sliding puzzle "proven" by one step, then 45 s without a move)
PENSEE_RATEE27 = 2               # coach calls in a row whose thinking gave no answer in its budget ...
SANS_PENSEE27 = 3                # ... after which this many calls are asked without thinking (measured: four
                                 # overruns in a row on a puzzle, 11 to 15 s each, before every fallback)
DIRECTIONS27 = re.compile(r"arrow|wasd|\bw\W{0,3}a\W{0,3}s\W{0,3}d\b|\b(?:up|down|left|right)\b|d-?pad|cursor", re.I)

ACTEUR27 = ACTEUR21+"""
When two screenshots are given, the first, smaller one is the screen at your previous reply and the last one is NOW: compare them to see what your last input did.
LESSONS, when given, are what earlier failures in this game taught: do not repeat them."""

COACH27 = f"""You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, and a log of recent inputs with how much the screen changed while each ran. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0, and the score kept is the best value reached in the game's time: after a game over start again at once and try to beat it.

{COMMANDES21}

Tactics by kind of game:
- Clicker / idle / incremental / tycoon / management: click the main resource fast (clicks), buy every upgrade or producer as soon as it is affordable, open every tab and panel to find new actions; never press reset, restart, new game or prestige.
- Tower defence: build on free tiles right beside the path (near its start and at its bends), upgrade the best towers with spare money, call the next wave early whenever the defence holds.
- Merge / slide puzzles: move fast with a corner strategy: alternate two directions, a third when nothing moves, the fourth only when forced.
- Platformer / runner: move toward the goal (usually right or up), jump over gaps, hazards and enemies, collect items; in endless runners jump or duck as each obstacle comes close.
- Shooter / arena / space: keep firing at the nearest enemy, keep moving but away from walls and corners, dodge bullets, take power-ups.
- Racing / driving: hold accelerate and follow the road; when Left and Right rotate the car, steer by the angle between its heading and the road ahead; stuck off the road, reverse briefly, then turn toward it.
- Puzzle / board / logic / grid movement: work out the rule, make deliberate moves that make progress, never repeat a move that did nothing, restart or skip a level you cannot solve; one tap is one move, a held key moves once.
- Card games: free the low cards first, uncover hidden cards, draw only when nothing else moves.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs, avoid dying.
- Sports / physics / aiming: aim with care, then correct direction and power from what the last shot did. Rhythm: press each key as its note reaches the line.
- Tutorials and dialogs: read the text and do exactly what it says; the game often waits until you do.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Review the game like a coach watching a replay. A CHANGES picture, when given, shows the pixels that changed between the last two screenshots in their own colours on dark grey: use it to see what moves and what your inputs did. When the screen changed completely, the first picture is the screen just before that: look at it for what ended the run or what was completed.

MODE says who plays between your replies. live: the game moves on its own (action, shooters, racing, platformers, rhythm, idle and clicker games, tower defence while a wave runs), or many quick moves beat a few careful ones: a fast player follows your PLAN several times a second until your next reply. turns: nothing on screen changes until an input is made, each move counts, and moves are made with the mouse (puzzles with few or limited moves, board and card games, turn-based strategy, aiming between shots): then ONLY your ACT runs, once, exactly as written, and nothing else touches the game until your next reply, which comes as soon as the screen settles. In turns mode think each move through, take positions from the NOW screenshot, and check in LEARNED what your last ACT did. When unsure, say live.

This is one conversation for the whole game: your earlier replies and your reasoning are above, and each new message shows what happened since. Build on what you established; change it where the new screenshots contradict it.

Reply in exactly this format, one short line each:
STATE: menu, playing or over
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did
PLAN: the best concrete tactic for the next 30 seconds (where to click on the grid, which keys, what to avoid)
MODE: live or turns
ACT: one line of commands to run now (turns: your move, played once as written)
REFLECT: only after a game over, a lost life or a failed level: one line, its cause and what to do differently; else none"""

CHAMP27 = re.compile(r"^\s*\**\s*(STATE|SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|REFLECT)\s*\**\s*:\s*\**\s*(.*)$", re.I | re.M)
MENU27 = ("menu", "over")


class Conversation27:
    """One game's coach conversation: the user turns and the coach's replies with their reasoning, appended and
    never rewritten between two cuts, so the server reuses the prefix it has already read."""

    def __init__(self):
        self.messages, self.tours, self.jetons, self.coupes = [], 0, 0, 0
        self.pensee_dans_texte = False                       # set when the server refuses the reasoning field

    def ajouter(self, question, texte, pensee, jetons):
        reponse = {"role": "assistant", "content": texte}
        if pensee and self.pensee_dans_texte:
            reponse["content"] = "<think>\n"+pensee+"\n</think>\n\n"+texte
        elif pensee:
            reponse["reasoning_content"] = pensee
        self.messages += [question, reponse]
        self.tours += 1
        self.jetons = jetons

    def plier(self):
        """The server refused the separate reasoning field: carry the reasoning inside the content."""
        self.pensee_dans_texte = True
        for message in self.messages:
            pensee = message.pop("reasoning_content", None)
            if pensee:
                message["content"] = "<think>\n"+pensee+"\n</think>\n\n"+message["content"]

    def couper(self, tete):
        """Back to the last exchanges, pictures kept in the last one only, `tete` (the brief and the journal's
        digest) in front. True when something was cut."""
        if self.jetons < CONVO_COUPE27 or len(self.messages) < 2*(CONVO_GARDE27+1):
            return False
        gardes = json.loads(json.dumps(self.messages[-2*CONVO_GARDE27:]))
        for message in gardes[:-2]:
            if message["role"] == "user" and isinstance(message["content"], list):
                message["content"] = [p for p in message["content"] if p.get("type") == "text"]
        premier = gardes[0]["content"]
        for partie in premier if isinstance(premier, list) else ():
            if partie.get("type") == "text":
                partie["text"] = tete+"\n\n"+partie["text"]
                break
        self.messages, self.jetons = gardes, 0
        self.coupes += 1
        return True


class Client27(Client21):
    """The model server for both roles: the player's one line (thinking off) and the coach's conversation
    (thinking on, at the effort asked, its reasoning kept from turn to turn)."""

    def __init__(self, url=URL21, modele=MODELE21, ouvrir=urlopen, echantillon=None):
        super().__init__(url, modele, ouvrir)
        self.echantillon = dict(echantillon or {})           # sampling fields of the player, greedy without
        self.compte = Counter()

    def _poster(self, corps, delai, role):
        requete = Request(self.url, data=json.dumps(corps).encode(),
                          headers={"Content-Type": "application/json", "X-GGA-Phase22-Role": role})
        with self.ouvrir(requete, timeout=delai) as reponse:
            sortie = json.loads(reponse.read())
        usage = sortie.get("usage") or {}
        choix = sortie["choices"][0]
        self.compte[role+"_appels"] += 1
        self.compte[role+"_tronques"] += int(choix.get("finish_reason") == "length")
        self.compte[role+"_entree"] += int(usage.get("prompt_tokens") or 0)
        self.compte[role+"_sortie"] += int(usage.get("completion_tokens") or 0)
        self.compte[role+"_cache"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return choix, usage

    def demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        corps = {"model": self.modele, "max_tokens": int(jetons), "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True,
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": [*map(self._image, images), {"type": "text", "text": texte}]}]}
        if ligne:
            corps["stop"] = ["\n"]
            corps.update(self.echantillon)
        choix, _ = self._poster(corps, 15 if ligne else 60, "actor" if ligne else "coach")
        message = choix.get("message") or {}
        sortie = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", sortie).strip()

    def converser(self, conversation, systeme, images, texte, jetons, *, effort="medium", attendu="SCREEN",
                  pensee=True):
        """One coach call inside the game's conversation; the turn and the reply are appended to it. Returns
        what the call cost and gave: text, characters of thinking, tokens, whether the answer had to be asked
        again without thinking. pensee=False asks for the answer alone from the start."""
        direct = not pensee
        question = {"role": "user", "content": [*map(self._image, images), {"type": "text", "text": texte}]}
        corps = {"model": self.modele, "temperature": .6, "top_p": .95, "top_k": 20, "skip_special_tokens": True,
                 "max_tokens": PENSEE27[effort]+int(jetons),
                 "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": effort},
                 "messages": [{"role": "system", "content": systeme}, *conversation.messages, question]}
        if direct:
            corps.update(temperature=0., top_p=1., top_k=1, max_tokens=int(jetons),
                         chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True})
            self.compte["coach_directs"] += 1
        try:
            choix, usage = self._poster(corps, 150, "coach")
        except HTTPError as erreur:
            if erreur.code not in (400, 422) or conversation.pensee_dans_texte or not any(
                    "reasoning_content" in m for m in conversation.messages):
                conversation.jetons = 10**9                  # a conversation too long must not fail every call
                raise
            conversation.plier()
            corps["messages"] = [{"role": "system", "content": systeme}, *conversation.messages, question]
            choix, usage = self._poster(corps, 150, "coach")
        except Exception:
            conversation.jetons = 10**9
            raise
        message = choix.get("message") or {}
        sortie = re.sub(r"(?s)<think>.*?</think>", "", message.get("content") or "").strip()
        pensee = (message.get("reasoning_content") or "").strip()
        jetons_vus = int(usage.get("prompt_tokens") or 0)+int(usage.get("completion_tokens") or 0)
        repli = not direct and (not sortie or choix.get("finish_reason") == "length" or attendu not in sortie.upper())
        if repli:                                            # the thinking ran over: ask for the answer alone
            self.compte["coach_replis"] += 1
            court = json.loads(json.dumps(corps))
            court.update(temperature=0., top_p=1., top_k=1, max_tokens=int(jetons),
                         chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True})
            court["messages"][-1]["content"][-1]["text"] += (
                "\n\nYOUR ANALYSIS SO FAR (unfinished):\n"+pensee[-3000:]+"\n\nNow reply in exactly the required format.")
            choix2, usage2 = self._poster(court, 60, "coach")
            sortie = ((choix2.get("message") or {}).get("content") or "").strip()
            jetons_vus = max(jetons_vus, int(usage2.get("prompt_tokens") or 0)+int(usage2.get("completion_tokens") or 0))
        conversation.ajouter(question, sortie, pensee, jetons_vus)
        return {"texte": sortie, "pensee": len(pensee), "jetons": jetons_vus, "repli": repli, "direct": direct,
                "cache": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                "entree": int(usage.get("prompt_tokens") or 0)}


class Coach27:
    """One coach request at a time, in a thread: step() never waits for it."""

    def __init__(self):
        self.fil, self.boite = None, None

    def libre(self, partie):
        return self.fil is None or not self.fil.is_alive() or self.boite is None or self.boite["partie"] != partie

    def lancer(self, partie, t, travail, **contexte):
        boite = {"partie": partie, "t": t, "reponse": None, "erreur": None, "ms": None, **contexte}

        def tache():
            debut = perf_counter()
            try:
                boite["reponse"] = travail()
            except Exception as erreur:
                boite["erreur"] = f"{type(erreur).__name__}: {erreur}"[:160]
            boite["ms"] = (perf_counter()-debut)*1000

        self.boite, self.fil = boite, threading.Thread(target=tache, daemon=True)
        self.fil.start()

    def recevoir(self):
        """The finished request's box, once."""
        if self.boite is None or self.fil.is_alive():
            return None
        boite, self.boite = self.boite, None
        return boite


def lire27(texte):
    """The commands of a line, as the Phase 21 reader gives them. That reader stops on a line made of
    separators alone (measured: the player once answered ';'): such a line holds no command."""
    try:
        return lire21(texte)
    except IndexError:
        return []


def directions27(controles):
    """May this game be walked tile by tile with the keyboard? Yes, unless its controls are written and name no
    direction key: a game played with the mouse alone is never handed to the tile walker."""
    texte = str(controles or "").strip()
    return not texte or bool(DIRECTIONS27.search(texte))


def gris27(image):
    return np.asarray(image.convert("L"), dtype=np.uint8)


def trame_tracee27(gris, trame):
    """A lattice is a tile world's only when the picture draws it: at least two of its lines each way run as
    an edge over half their length (the lines of a grid, or the walls around the floor). A lattice read off
    the edges of a few small things has no such line."""
    x0, y0 = int(round(trame.ox)), int(round(trame.oy))
    x1, y1 = int(round(trame.ox+trame.colonnes*trame.tw)), int(round(trame.oy+trame.lignes*trame.th))
    h, l = gris.shape
    if x1-x0 < 8 or y1-y0 < 8:
        return False
    g = gris.astype(np.int16)
    tracees = []
    for axe, pas, debut, n in ((1, trame.tw, trame.ox, trame.colonnes), (0, trame.th, trame.oy, trame.lignes)):
        compte = 0
        for k in range(n+1):
            v = int(round(debut+k*pas))
            if not 1 <= v < (l if axe else h)-1:
                continue
            ecart = np.abs(g[y0:y1, v+1]-g[y0:y1, v-1]) if axe else np.abs(g[v+1, x0:x1]-g[v-1, x0:x1])
            compte += int(ecart.size and float((ecart > GRILLE_TRAIT27).mean()) >= .5)
        tracees.append(compte)
    return min(tracees) >= 2


class Monde27(Monde26b):
    """The tile world of Phase 26B with one more care: the step that finds out whether a thing can be pushed
    is not taken from a side that would leave the thing against something, while anything else is worth a
    step. A box pushed one tile toward a wall can never be pulled back; from another side the same test
    costs nothing. It is a preference, never a ban: when nothing else is left to do, the step is taken."""

    def _pousse_risquee(self, chemin):
        """The lock that forbids the last step of this walk, when that step would test an unknown rare thing
        by pushing it one tile onto floor with no floor behind; None when the step is fine."""
        if not chemin or self.joueur is None or self.lecture is None:
            return None
        ici = self.joueur
        for dr, dc in chemin[:-1]:
            ici = (ici[0]+dr, ici[1]+dc)
        dr, dc = chemin[-1]
        chose, pose, fond = ((ici[0]+k*dr, ici[1]+k*dc) for k in (1, 2, 3))
        if not self.trame.dedans(*chose) or not self.trame.dedans(*pose):
            return None
        if self.passable(chose) is not None or not self._rare(int(self.lecture.types[chose])):
            return None                                      # known, or not a thing: an ordinary step
        if self.passable(pose) is not True:
            return None                                      # nothing proves it would move at all
        if self.trame.dedans(*fond) and self.passable(fond) is True:
            return None                                      # floor behind where it would land: it can go on
        return (self.salle(), *chose, dr, dc)

    def _plan_exploration(self, touches, marge=2, choses=False):
        chemin = super()._plan_exploration(touches, marge, choses)
        poses = []
        try:
            for _ in range(4):
                verrou = self._pousse_risquee(chemin)
                if verrou is None or verrou in self.verrous:
                    break
                self.verrous[verrou] = self.version          # for the time of this plan only
                poses.append(verrou)
                autre = super()._plan_exploration(touches, marge, choses)
                if autre is None:                            # nothing else is worth a step: the test is taken
                    self.compte["pousses_risquees"] += 1
                    break
                self.compte["pousses_evitees"] += 1
                chemin = autre
        finally:
            for verrou in poses:
                self.verrous.pop(verrou, None)
        return chemin


class Tuiles27(AgentPhase26B):
    """The Phase 26B agent as this phase's tile specialist: the same agent on the careful tile world."""

    def reset_episode(self, info, image):
        super().reset_episode(info, image)
        self.monde = Monde27(self.vision.mapper.reduction)


class AgentPhase27(AgentPhase21):
    def __init__(self, client=None, *, pilotes=False, bouclier=False, deux_vues=True, grille=True, effort="medium"):
        self.pilotes, self.avec_bouclier = bool(pilotes), bool(bouclier)
        self.deux_vues, self.avec_grille = bool(deux_vues), bool(grille)
        self.effort = effort
        self.delegue = None
        self.bac27 = Bac27() if self.pilotes else None       # one interpreter apart for the whole session
        super().__init__(client or Client27())
        self.coach = Coach27()
        self.latences_coach27 = []
        self.statistiques.update({nom: 0 for nom in (
            "coach27_reponses", "coach27_erreurs", "coach27_perimes", "coach27_replis", "coach27_coupes",
            "coach27_directs", "grille_souris27",
            "audits27", "notes_echec27", "ruptures27", "echecs27", "tours27", "coups_tour27", "tours_refuses27",
            "conseils_joues27", "sondes_retenues27", "grille_essais27", "grille_trames27", "grille_remises27",
            "grille_rendues27", "pas_delegue27", "pilotes_recus27", "pilotes_lances27", "pas_pilote27",
            "bouclier_vetos27")})
        self.conseils_ignores = Counter()

    # ---- a game ----
    def _nouvelle(self):
        super()._nouvelle()
        if self.delegue is not None:
            self._rendre(self.dernier_t, "new game")
        self.journal27, self.notes27, self.audit27 = Journal27(), Notes27(), Audit27()
        self.conversation = Conversation27()
        self.conseil = None                                  # the coach's last command and the screen it was for
        self.etat_coach, self.etat_coach_t = "", -1e9
        self.rupture_t, self.avant_rupture = -1e9, None      # (time, jpeg, time of the break) of the frame before it
        self.vue_avant = None                                # the player's view at its previous reply
        self.tour, self.tour_ops, self.tour_fin, self.tour_t = False, None, None, 0.
        self.tour_coups, self.tour_calme, self.tour_vif, self.tour_vif_avant = 0, 0, 0., 0.
        self.trames, self.trame_essais, self.grille_close, self.grille_prouvee = [], 0, False, False
        self.trame_calme, self.bilan_delegue = False, {}
        self.directions = True                               # until the controls say the mouse alone plays
        self.pensee_ratee, self.sans_pensee = 0, 0
        self.delegue_etat, self.delegue_t, self.delegue_vif_t, self.delegue_pas = "", 0., 0., 0
        self.pilotage = Pilotage27(self.bac27) if self.pilotes else None
        self.bouclier = Bouclier27() if self.avec_bouclier else None

    # ---- one decision ----
    def _decider(self, obs):
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        info = getattr(obs, "info", None) or {}
        retour = getattr(obs, "last_action", None) or {}
        brief = str(info.get("description", ""))
        relance = any(d.get("code") in ("reload", "relaunch") for d in retour.get("dropped") or ())
        if (relance or t < self.dernier_t-.5 or (t == self.dernier_t and not retour and self.pas)
                or (self.brief is not None and brief != self.brief)):
            self._nouvelle()
        self.brief, self.dernier_t = brief, t
        if self.delegue is not None:
            # a tile world, on trial or proven: its agent has every decision to itself. Nothing of this loop
            # runs before it (not even the decoding of the frame): its steps are verified on the grid of
            # decisions, and a decision that comes late is a step lost
            action = self._deleguer(obs, t)
            if action is not None:
                return action
        image = Image.open(io.BytesIO(obs.image)).convert("RGB")
        largeur, hauteur = int(info.get("width") or image.size[0]), int(info.get("height") or image.size[1])
        if not self.pas:
            self.candidats = candidats21(info.get("controls", ""))
            self.directions = directions27(info.get("controls", ""))
            self.statistiques["grille_souris27"] += int(not self.directions)

        reduit = reduit21(image)
        delta = 1. if self.reduit is None else float(np.abs(reduit-self.reduit).mean())
        actif = max(delta, self._mouvement(obs)) if self.reduit is not None else 1.
        if self.en_cours is not None and self.reduit is not None:
            self.en_cours["change"] = max(self.en_cours["change"] or 0., delta)
            self.en_cours["actif"] = max(self.en_cours["actif"], actif)
        if self.suivant is not None:
            self._clore(self.en_cours)
            self.en_cours, self.suivant = self.suivant, None
            self.latence = min(1.5, max(.2, .7*self.latence+.3*(t-self.en_cours["t"])))
            self.engage_fin = t+self.en_cours["engage"]
        self.fenetre = max(self.fenetre, actif)
        self.tour_calme = self.tour_calme+1 if actif < FIGE21 else 0
        if delta > RUPTURE21 and self.images and self.pas > 2:
            self.rupture_t = t
            if self.avant_rupture is None:                   # the first break since the coach last looked: a
                self.avant_rupture = (*self.images[-1], t)   # game-over panel that follows is not "before"
            if self.grille_prouvee and self.delegue is None:  # a new screen of a game of tiles: look again
                self.grille_close, self.trame_essais = False, 0
                self.trames.clear()
            self.statistiques["ruptures27"] += 1
            self.journal27.ajouter(t, F_RUPTURE27, f"screen changed by {100*delta:.0f}%", delta)
            if self.bouclier is not None and self.pilotage is not None:
                self.bouclier.rupture(self.pilotage.suivi, t)
        self.reduit = reduit
        cle = cle21(reduit)
        refus = self._refus(retour)
        if isinstance(retour.get("wall_latency_s"), (int, float)):
            self.ages_application_ms.append(retour["wall_latency_s"]*1000)
        self.cadre.voir(image, largeur, hauteur)
        self.images.append((t, obs.image))
        self.pas += 1

        self._conseiller(info, t, delta, refus, cle)

        depart = self._depart(image, t)
        if depart is not None:
            return self._hors_journal(depart, largeur, hauteur)
        if self.avec_grille and self._trame(image, t, actif):
            action = self._deleguer(obs, t)
            if action is not None:
                return action
        if self.pilotage is not None:
            self.pilotage.voir(image, self.cadre.image, t, self._tenues(), rupture=delta > RUPTURE21)
            if self.pilotage.actif():
                action = self._piloter(t, delta, refus, largeur, hauteur, cle)
                if action is not None:
                    return action

        if self.tour:                                        # turns: the coach's move is the only input
            if t-self.tour_t > COACH_PERIME27+15.:
                self._quitter_tours(t, "no reply")
            elif self.tour_ops:
                ops, self.tour_ops = self.tour_ops, None
                self.tour_coups += 1
                self.statistiques["coups_tour27"] += 1
                action = self._envoyer(ops, "tour", largeur, hauteur, t, cle)
                self.tour_fin = t+self.latence+self.suivant["engage"]+TOUR_POSE27
                return action
            else:
                if self.tour_fin is not None and t >= self.tour_fin+TOUR_CALME27:
                    self.tour_vif = max(self.tour_vif, actif)
                return Action("skip", {}, {"phase21": "tour: wait"})

        if (self.en_cours is not None and t+self.latence < self.engage_fin-.05 and delta <= RUPTURE21
                and not refus):
            self.statistiques["engages21"] += 1
            return Action("skip", {}, {"phase21": "engage"})

        self.fige = self.fige+1 if self.fenetre < FIGE21 else 0
        self.fenetre = 0.
        coince = self.fige >= 3 or self._boucle()
        raison = garde_coach27(self.conseil, t, self.cadre.ecran, reduit, self.sans_effet.get(cle, ()),
                               self.journal27, GAIN_RECENT27) if coince else "not stuck"
        if self.fige >= SONDER21 and self.fige % 2 == 0 and self._sonde_permise(t):
            mode, texte = "sonde", SONDES21[self.sonde % len(SONDES21)]
            self.sonde += 1
            self.statistiques["sondes21"] += 1
        elif not raison:                                     # stuck, and the coach's command is fresh for this screen
            self.conseil["pris"] = True
            self.statistiques["conseils_joues27"] += 1
            return self._envoyer(self.conseil["ops"], "coach", largeur, hauteur, t, cle)
        else:
            if coince and self.conseil is not None and raison not in ("none", "spent"):
                self.conseils_ignores[raison] += 1
            mode, texte = "acteur", self._acteur(image, info, t, refus, cle)
        ops = lire27(texte)
        if mode == "acteur":
            if ops:
                self.statistiques["macros_strictes"] += 1
                self.reponses_valides = (self.reponses_valides+[texte[:120]])[-12:]
            else:
                self.statistiques["vides21"] += 1
                self.reponses_invalides = (self.reponses_invalides+[texte[:120]])[-12:]
                if self.fige < 3:
                    ops, mode = self._dernier_bon(), "repete"
                    self.statistiques["repetes21"] += bool(ops)
            if self.bouclier is not None and self.pilotage is not None and ops:
                garde = self.bouclier.filtrer(ops, self.pilotage.suivi, t)
                if garde is not ops:
                    ops = garde
                    self.statistiques["bouclier_vetos27"] += 1
        return self._envoyer(ops, mode, largeur, hauteur, t, cle)

    def _tenues(self):
        """The command of the program that ran over the interval just seen, for whoever tracks the player."""
        entree = self.en_cours
        return entree["cmd"] if entree is not None and self.dernier_t-entree["t"] < 2. else None

    def _sonde_permise(self, t):
        """Blind probes are for the first seconds, for a screen the coach reads as a menu, and for a screen
        frozen for very long: elsewhere they break a game that was only waiting."""
        if t <= SONDES_LIBRES27 or (self.etat_coach in MENU27 and t-self.etat_coach_t <= 30.) or (
                self.fige >= 60 and self.fige % 8 == 0):
            return True
        self.statistiques["sondes_retenues27"] += 1
        return False

    def _clore(self, entree):
        super()._clore(entree)
        if entree is None or entree["change"] is None:
            return
        self.journal27.ajouter(entree["t"], F_ACTION27, f"{entree['cmd'][:120]} -> {100*entree['change']:.1f}%",
                               100*entree["actif"] if entree["actif"] >= FIGE21 else 0.)
        if entree["cle"] and entree["actif"] < FIGE21:
            self.journal27.ajouter(entree["t"], F_VAIN27, f"{entree['cmd'][:120]} @ {entree['cle']}")

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle):
        action = super()._envoyer(ops, mode, largeur, hauteur, t, cle)
        if mode == "tour":
            self.journal27.ajouter(t, F_TOUR27, self.suivant["cmd"][:120])
        return action

    # ---- the player ----
    def _acteur(self, image, info, t, refus, cle):
        texte = [self._brief(info), self._temps(info, t)]
        if self.notes:
            texte.append("NOTES from your coach:\n"+self.notes)
        lecons = self.notes27.texte(t)
        if lecons:
            texte.append("LESSONS from earlier failures in this game:\n"+lecons)
        texte.append("Recent inputs (oldest first):\n"+self._journal(4))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        vue = self.cadre.vue(image)
        vues = [vue]
        if self.deux_vues and self.vue_avant is not None and self.vue_avant[1] == self.cadre.image:
            petite = self.vue_avant[0].copy()
            petite.thumbnail((VUE_AVANT27, VUE_AVANT27))
            vues = [petite, vue]
            texte.append("The first, smaller screenshot is the screen at your previous reply; the last is NOW. Your commands:")
        else:
            texte.append("The screenshot is NOW. Your commands:")
        self.vue_avant = (vue, self.cadre.image)
        debut = perf_counter()
        try:
            reponse = self.client.demander(ACTEUR27, vues, "\n".join(texte), ACTEUR_JETONS27, ligne=True,
                                           temperature=.35 if self.fige >= 2 or self._boucle() else 0.)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            return ""
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.statistiques["reponses"] += 1
        return reponse

    # ---- the coach ----
    def _conseiller(self, info, t, delta, refus, cle):
        boite = self.coach.recevoir()
        if boite is not None:
            self.latences_coach27.append(boite["ms"])
            self.latences_coach_ms.append(boite["ms"])
            if boite["erreur"]:
                self.statistiques["coach27_erreurs"] += 1
                self.erreurs_vlm = (self.erreurs_vlm+["coach "+boite["erreur"]])[-12:]
                self.journal27.ajouter(t, F_ERREUR27, "coach "+boite["erreur"][:80])
            elif boite["partie"] != self.partie or t-boite["t"] > COACH_PERIME27:
                self.statistiques["coach27_perimes"] += 1
            else:
                self._noter27(boite, t)
        reste = info.get("remaining_s")
        audit = self.coach.libre(self.partie) and not self.tour and self.audit27.du(t, reste, self.journal27)
        depuis = None if self.coach_t is None else t-self.coach_t
        if self.tour:                                        # turns: again once the move has played and settled
            du = (self.tour_ops is None and self.tour_fin is not None and t >= self.tour_fin
                  and (self.tour_calme >= 3 or t >= self.tour_fin+TOUR_MAX27))
        else:
            ecart = COACH_VIF27 if self.pilotage is not None and self.pilotage.actif() else COACH_ECART21
            du = (depuis is None or depuis >= ecart
                  or (depuis >= COACH_MIN21 and (self.fige >= 3 or delta > RUPTURE21 or self._boucle())))
        if not (du or audit) or not self.coach.libre(self.partie):
            return
        self._demander_coach(info, t, refus, cle, audit)

    def _vues_coach27(self, t):
        vues = self._vues_coach(t)                           # (the frame of this decision is always in)
        return vues[-2:] if self.conversation.tours else vues

    def _demander_coach(self, info, t, refus, cle, audit):
        vues = self._vues_coach27(t)
        premier = not self.conversation.tours
        texte = ([self._brief(info)] if premier else [])+[self._temps(info, t)]
        if premier and len(self.journal27):                  # a conversation started again mid-game
            texte.append(self.journal27.condense(t))
        if self.lectures:
            texte.append("Score readings so far: "+", ".join(f"{quand:.0f}s: {score}" for quand, score in self.lectures))
        texte.append("Recent inputs (oldest first"+("" if self.tour else "; in live mode they are what the fast player "
                     "or a controller sent, not your ACT, which runs only when the player is stuck")
                     + "):\n"+self._journal(8))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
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
        difference = image_diff27(images[-2], images[-1]) if len(images) >= 2 else None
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
            effort = "xhigh"
            texte.append("AUDIT: the score has stopped rising. Here is what the game's journal says:\n"
                         + self.journal27.condense(t)+"\nWhat you have been doing does not work. Say in LEARNED what "
                         "the journal shows, then give a PLAN that is different from the last ones.")
        elif self.tour:
            effort = "low"
        systeme = COACH27
        if self.pilotage is not None:
            systeme = self.pilotage.consigne(COACH27)
            if self.pilotage.veut_code():
                effort = "xhigh"
        if self.conversation.couper(self._brief(info)+"\n"+self.journal27.condense(t)+"\n(The earlier turns of this "
                                    "game were dropped to save memory; what they established is above.)"):
            self.statistiques["coach27_coupes"] += 1
        pensee = audit or self.sans_pensee <= 0             # an audit always thinks
        if not pensee:
            self.sans_pensee -= 1
            self.statistiques["coach27_directs"] += 1
        conversation, client = self.conversation, self.client
        self.coach.lancer(self.partie, t, lambda: client.converser(conversation, systeme, images, "\n".join(texte),
                                                                    COACH_JETONS27, effort=effort, pensee=pensee),
                          cadre=self.cadre.ecran, reduit=self.reduit, audit=audit, effort=effort)
        self.coach_t = t

    def _noter27(self, boite, t):
        reponse = boite["reponse"]
        texte = reponse["texte"]
        self.statistiques["coach27_reponses"] += 1
        self.statistiques["coach_reponses"] += 1
        self.statistiques["coach27_replis"] += int(reponse["repli"])
        if not reponse.get("direct"):                        # a thinking that gives no answer twice in a row is
            self.pensee_ratee = self.pensee_ratee+1 if reponse["repli"] else 0     # skipped for a few calls
            if self.pensee_ratee >= PENSEE_RATEE27:
                self.sans_pensee = SANS_PENSEE27
        champs = {nom.upper(): valeur.strip() for nom, valeur in CHAMP27.findall(texte)}
        change = self.rupture_t > boite["t"]                 # the scene broke while the coach was thinking
        gardes = ("LEARNED", "PLAN") if change else ("SCREEN", "LEARNED", "PLAN")
        notes = [f"{nom}: {champs[nom][:NOTE27]}" for nom in gardes if champs.get(nom)]
        if notes:
            self.notes = "\n".join(notes)
            self.statistiques["coach_appliques"] += 1
        self.journal27.ajouter(boite["t"], F_COACH27, " | ".join(
            f"{nom}: {champs[nom][:70]}" for nom in ("SCREEN", "PLAN", "MODE") if champs.get(nom)) or texte[:120])
        score = champs.get("SCORE", "")
        if score and score != "?":
            self.lectures.append((boite["t"], score[:24]))
            self.journal27.ajouter(boite["t"], F_SCORE27, score[:40], nombre27(score))
        etat = champs.get("STATE", "").lower().split()
        if etat and not change:
            self.etat_coach, self.etat_coach_t = etat[0].strip(".,;"), t
            if self.etat_coach.startswith("over"):
                self.etat_coach = "over"
                self._echec(boite["t"], "game over: "+champs.get("SCREEN", "")[:60])
        reflet = champs.get("REFLECT", "")
        if self.notes27.noter(boite["t"], reflet):
            self.statistiques["notes_echec27"] += 1
            self.journal27.ajouter(boite["t"], F_NOTE27, reflet)
            self._echec(boite["t"], "failure noted by the coach")
        if self.sur_ouverture and champs.get("STATE", "").lower().startswith("playing"):
            self.modele_joue = True
        ops = [] if change else lire27("ACT: "+champs["ACT"]) if champs.get("ACT") else []
        self.conseil = {"t": boite["t"], "ops": ops, "cmd": ecrire21(ops), "cadre": boite["cadre"],
                        "reduit": boite["reduit"], "pris": False} if ops else None
        if self.pilotage is not None:
            code = source27(texte)
            if code is not None:
                self.statistiques["pilotes_recus27"] += 1
                if self.pilotage.recevoir(code, t):
                    self.statistiques["pilotes_lances27"] += 1
                self.journal27.ajouter(t, F_PILOTE27, self.pilotage.dernier_evenement()[:120])
        self._mode(champs, ops, t)

    def _echec(self, t, texte):
        dernier = self.journal27.choisir((F_ECHEC27,))[-1:]
        if dernier and t-dernier[0].t < 5.:
            return
        self.statistiques["echecs27"] += 1
        self.journal27.ajouter(t, F_ECHEC27, texte)
        if self.bouclier is not None:
            self.bouclier.confirmer(t)

    def _mode(self, champs, ops, t):
        """MODE: turns -> the coach's ACT is the only input until its next reply. It is refused when the move
        is not made with the mouse (the fast player's harm in turn games came from blind clicks, and a puzzle
        of key presses is played faster live), when a controller plays, or when the score is rising without it."""
        mots = re.sub(r"[^a-z]", " ", champs.get("MODE", "").lower()).split()
        souris = any(o.nom in ("clic", "clics", "glisser") or (o.nom == "tenir" and o.boutons) for o in ops)
        self.tour_vif_avant, self.tour_vif = self.tour_vif, 0.
        veut = bool(mots) and mots[0].startswith("turn") and bool(ops)
        if veut and souris and not (self.pilotage is not None and self.pilotage.actif()) and not (
                not self.tour and self.journal27.progresse(t, GAIN_RECENT27)):
            if not self.tour:
                self.statistiques["tours27"] += 1
            self.tour, self.tour_ops, self.tour_fin, self.tour_t = True, ops, None, t
            self.conseil = None
        else:
            if veut:
                self.statistiques["tours_refuses27"] += 1
            if self.tour:
                self._quitter_tours(t, "coach says live")

    def _quitter_tours(self, t, raison):
        self.tour, self.tour_ops, self.tour_fin = False, None, None
        self.journal27.ajouter(t, F_TOUR27, "turns mode left: "+raison)

    # ---- a controller written by the coach ----
    def _piloter(self, t, delta, refus, largeur, hauteur, cle):
        """One call of the running controller: its action, or None once it has handed back to the player."""
        faits = [[f.t, f.genre, f.texte, f.valeur] for f in self.journal27.choisir((F_SCORE27, F_ECHEC27, F_NOTE27))[-12:]]
        commande, evenement = self.pilotage.pas(t, delta > RUPTURE21, bool(refus), self.etat_coach in MENU27
                                                and t-self.etat_coach_t <= 20., faits)
        if evenement:
            self.journal27.ajouter(t, F_PILOTE27, evenement[:120])
        if commande is None:
            return None
        self.statistiques["pas_pilote27"] += 1
        if commande == "":                                   # keep the current input
            return Action("skip", {}, {"phase21": "pilote: keep"})
        ops = lire27(commande)
        if self.bouclier is not None and ops:
            garde = self.bouclier.filtrer(ops, self.pilotage.suivi, t)
            if garde is not ops:
                ops = garde
                self.statistiques["bouclier_vetos27"] += 1
        return self._envoyer(ops, "pilote", largeur, hauteur, t, cle)

    # ---- a proven tile world goes to the agent that was measured on tile worlds ----
    def _trame(self, image, t, actif):
        """True when this game has just been handed to the tile agent: a square lattice read twice with the
        same pitch on still frames of the game, the first seconds after the opening screen. A screen that
        moves by itself is not a game of tiles played step by step, whatever is drawn on it."""
        if (self.grille_close or self.delegue is not None or self.trame_essais >= GRILLE_ESSAIS27 or self.tour
                or not self.directions):
            return False
        calme, self.trame_calme = self.trame_calme, actif < FIGE21
        if self.pas % 5 or not (calme and self.trame_calme):
            return False
        self.trame_essais += 1
        self.statistiques["grille_essais27"] += 1
        l, h = image.size
        try:
            gris = gris27(image)
            trame = trame_fft26b(gris, self.cadre.image or (0, 0, l, h))
            if trame is not None and not trame_tracee27(gris, trame):
                trame = None
        except Exception:
            trame = None
        if trame is None:
            self.trames.clear()
            return False
        self.statistiques["grille_trames27"] += 1
        self.trames.append(trame.tw)
        if len(self.trames) < 2 or abs(self.trames[-1]-self.trames[-2]) > GRILLE_ACCORD27*self.trames[-1]:
            return False
        try:
            self.delegue = Tuiles27(Client26(ouvrir=self.client.ouvrir), macros26=True, outils26b=True)
        except Exception as erreur:
            self.erreurs_vlm = (self.erreurs_vlm+[f"tile agent: {type(erreur).__name__}: {erreur}"[:160]])[-12:]
            self.grille_close = True
            return False
        self.delegue_etat, self.delegue_t, self.delegue_vif_t, self.delegue_pas = "essai", t, t, 0
        self.statistiques["grille_remises27"] += 1
        self.journal27.ajouter(t, F_GRILLE27, f"lattice of {trame.tw:.0f} px tiles: handed to the tile agent")
        return True

    def _pas_grille(self):
        compte = self.delegue.statistiques
        return int(compte.get("grille_avance", 0))+int(compte.get("grille_pousse", 0))

    def _bilan_tuiles(self):
        """What the tile agent did, in its own counters."""
        d = self.delegue
        return {"grille": {k: v for k, v in d.statistiques.items() if k.startswith("grille_")},
                "paliers": dict(d.paliers), "monde": dict(d.monde.compte), "joueur": d.monde.joueur is not None}

    def _deleguer(self, obs, t):
        """The tile agent's action, or None when the game has just been taken back from it."""
        d = self.delegue
        action = d.step(obs, [])
        if d.etat != "playing" and t-self.delegue_t < 1.:    # it joins a game this loop already saw leave its
            d._changer("playing", t)                         # opening screen: it need not prove that again
        pas = self._pas_grille()
        if pas > self.delegue_pas:
            self.delegue_pas, self.delegue_vif_t = pas, t
        if d.grille_refusee:                                 # things slide across the tiles: its own verdict
            self._rendre(t, "not a tile world")
            return None
        if self.delegue_etat == "essai":
            if pas >= GRILLE_PAS27 and d.monde.joueur is not None:
                self.delegue_etat, self.grille_prouvee = "proprietaire", True
                self.journal27.ajouter(t, F_GRILLE27, "tile world proven: player found, tiles walked")
            elif t-self.delegue_t >= GRILLE_ESSAI_S27:
                self._rendre(t, "no player walked the tiles")
                return None
        elif t-self.delegue_vif_t >= (GRILLE_OISIVE27 if pas >= GRILLE_SUR27 else GRILLE_ESSAI_S27):
            self._rendre(t, "the tile walk stopped acting")
            return None
        self.statistiques["pas_delegue27"] += 1
        action.meta["phase27"] = "delegue: "+self.delegue_etat
        return action

    def _rendre(self, t, raison):
        try:
            tuiles = self._bilan_tuiles()
        except Exception:
            tuiles = {}
        d, self.delegue = self.delegue, None
        self.grille_close = True
        self.statistiques["grille_rendues27"] += 1
        self.bilan_delegue = {"raison": raison, "pas": self.delegue_pas, "etat": self.delegue_etat, **tuiles}
        if hasattr(self, "journal27"):
            self.journal27.ajouter(max(0., t), F_GRILLE27, "taken back: "+raison)
        self.en_cours = self.suivant = None                  # what ran under the tile agent is not the player's
        self.fige, self.fenetre = 0, 0.
        self.reduit, self.vue_avant, self.avant_rupture = None, None, None    # nor what this loop last saw
        self.images.clear()
        threading.Thread(target=d.fermer, args=(2.,), daemon=True).start()

    # ---- what a run leaves ----
    def bilan27(self):
        compte = getattr(self.client, "compte", Counter())
        coach = sorted(self.latences_coach27)
        return {**self.bilan21(), "statistiques": dict(self.statistiques), "journal": dict(self.journal27.compte),
                "faits": len(self.journal27), "notes_echec": [l for _, l in self.notes27.lignes][-3:],
                "conseils_ignores": dict(self.conseils_ignores), "client": dict(compte),
                "coach_ms": {"n": len(coach), "p50": coach[len(coach)//2] if coach else None,
                             "max": coach[-1] if coach else None},
                "conversation": {"tours": self.conversation.tours, "jetons": self.conversation.jetons,
                                 "coupes": self.conversation.coupes},
                "delegue": {"etat": self.delegue_etat, "pas": self.delegue_pas, **self.bilan_delegue,
                            **(self._bilan_tuiles() if self.delegue is not None else {})},
                "pilotage": self.pilotage.bilan() if self.pilotage is not None else None,
                "bouclier": self.bouclier.bilan() if self.bouclier is not None else None,
                "erreurs": list(self.erreurs_vlm)}

    def fermer(self, delai=2.):
        if self.delegue is not None:
            self.delegue.fermer(delai)
            self.delegue = None
        if self.bac27 is not None:
            self.bac27.fermer()
