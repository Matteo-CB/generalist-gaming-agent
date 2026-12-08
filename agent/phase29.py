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

Nothing here knows a game.
"""
from __future__ import annotations

import re
from time import perf_counter
from urllib.error import HTTPError

from PIL import Image

from agent.phase21 import GRILLE21, PETIT21, quadriller21
from agent.phase27 import ACTEUR27, ACTEUR_JETONS27, VUE_AVANT27, AgentPhase27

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


class AgentPhase29(AgentPhase27):
    def __init__(self, client=None, *, pilotes=True, grammaire=False, requete=False, effort_constant=False,
                 coach_apres=False, priorite=False):
        # the reply decoded under the command language, and the requests' priority: for the session, until an
        # engine refuses them
        self.grammaire_active, self.priorite_active = bool(grammaire), bool(priorite)
        self.contrainte_echecs = 0
        self.requete29 = bool(requete)                       # one picture, the stable text with the instructions
        self.effort_constant, self.coach_apres = bool(effort_constant), bool(coach_apres)
        self.coach_du = None                                 # the coach request of this decision, not started yet
        super().__init__(client, pilotes=pilotes, bouclier=False, effort=EFFORT29)
        self.statistiques.update({nom: 0 for nom in (
            "reponses_grammaire29", "contraintes_lachees29", "requetes29", "coachs_apres29", "efforts_tenus29")})
        if self.effort_constant or self.priorite_active:
            self._tenir_coach29()

    # ---- the coach: one effort, its request after the player's ----
    def _tenir_coach29(self):
        """The coach's calls are asked at one effort whatever the loop says (a controller to write again, a turn
        game, an audit); and every request carries its priority for an engine that sorts by it, the player's
        above the coach's. An engine that refuses the field is asked again without it at once, and for the rest
        of the session."""
        agent, client = self, self.client
        converser, poster = client.converser, client._poster

        def tenu(conversation, systeme, images, texte, jetons, *, effort="medium", **autres):
            if agent.effort_constant and effort != EFFORT29:
                effort = EFFORT29
                agent.statistiques["efforts_tenus29"] += 1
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

    def _demander_coach(self, info, t, refus, cle, audit):
        if not self.coach_apres:
            return super()._demander_coach(info, t, refus, cle, audit)
        self.coach_du = (info, t, refus, cle, audit)         # started in step(), once this decision's action is known

    def step(self, obs, tools):
        action = super().step(obs, tools)
        if self.coach_du is not None:
            du, self.coach_du = self.coach_du, None
            if self.coach.libre(self.partie):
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
        vue.thumbnail((COTE_ACTEUR29, COTE_ACTEUR29))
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
            vues = [self._vue29(image)]
            mobile.append("The screenshot is NOW. Your commands:")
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

