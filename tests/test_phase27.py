"""Phase 27: the journal, the thinking coach and its conversation, turns mode, the guarded coach command, tile
worlds handed to the Phase 26B agent, the sandboxed controllers with their shadow and their guard, the shield.

The small games below are drawn by this file; none borrows a colour, a size or a rule from the bench, from
the public games or from any game of a test set.
"""
import io
import json
import math
import sys
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest
from PIL import Image

from agent.codepolicy27 import (APPEL_MAX_S27, CIBLE_MS27, LENT_MS27, OMBRE_S27, OMBRE_VIF_S27, Bac27, Pilotage27,
                                Suivi27, choses27,
                                direction27, source27, valider27, vue27)
from agent.phase21 import COACH_ECART21, Op21, ecrire21, lire21, reduit21
from agent.phase27 import (ACTEUR_JETONS27, COACH27, COACH_PERIME27, CONVO_COUPE27, CONVO_GARDE27, GRILLE_ESSAI_S27,
                           GRILLE_OISIVE27, GRILLE_SUR27, PENSEE27, PENSEE_RATEE27, SANS_PENSEE27, AgentPhase27,
                           Client27, Conversation27, directions27, lire27, trame_tracee27)
from agent.prolong27 import (AUDIT_PARTS27, F_ACTION27, F_COACH27, F_ECHEC27, F_NOTE27, F_SCORE27, F_VAIN27,
                             GARDE_AGE27, Audit27, Journal27, Notes27, garde_coach27, image_diff27, nombre27)
from agent.reflex27 import ALPHA27, Bouclier27, alarmes27, ecart27, fuite27, rejouer27
from tests.test_phase26b import MondeTuiles, jpeg

COACH_JOUE = ("STATE: playing\nSCREEN: a field with things\nSCORE: 10\nLEARNED: the arrows move the square\n"
              "PLAN: go right\nMODE: live\nACT: hold ArrowRight 400\nREFLECT: none")


# ---- a model server that answers what a test tells it to ----

class FauxServeur27:
    def __init__(self, acteur="hold ArrowRight 300", coach=COACH_JOUE, pensee="I look at the screen."):
        self.acteur, self.coach, self.pensee = acteur, coach, pensee
        self.corps, self.roles, self.fins, self.refuser_pensee = [], [], [], False

    def __call__(self, requete, timeout):
        corps = json.loads(requete.data)
        role = "actor" if corps.get("stop") == ["\n"] else "coach"
        self.corps.append(corps)
        self.roles.append(role)
        if self.refuser_pensee and any("reasoning_content" in m for m in corps["messages"]):
            raise HTTPError("http://x", 400, "reasoning_content not accepted", {}, io.BytesIO(b""))
        pense = corps.get("chat_template_kwargs", {}).get("enable_thinking")
        texte = self.acteur if role == "actor" else self.coach
        texte = texte(corps) if callable(texte) else texte
        fin = self.fins.pop(0) if self.fins and role == "coach" else "stop"
        message = {"content": "" if fin == "length" else texte}
        if pense:
            message["reasoning_content"] = self.pensee
        sortie = {"choices": [{"message": message, "finish_reason": fin}],
                  "usage": {"prompt_tokens": 1000+400*len(corps["messages"]), "completion_tokens": 40,
                            "prompt_tokens_details": {"cached_tokens": 600}}}
        return SimpleNamespace(read=lambda: json.dumps(sortie).encode(), status=200,
                               __enter__=lambda s: s, __exit__=lambda *a: None)


class _Reponse27:
    def __init__(self, data):
        self.data, self.status = data, 200

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def serveur27(**options):
    """The fake server as the `ouvrir` a client takes (a context manager per call)."""
    faux = FauxServeur27(**options)

    def ouvrir(requete, timeout):
        return _Reponse27(faux(requete, timeout).read())
    ouvrir.faux = faux
    return ouvrir


# ---- a small real-time game: a square the arrows move, things that fall, a counter that counts ----

FOND27, MOI27, ROUGE27, VERT27 = (16, 18, 28), (240, 240, 232), (220, 50, 60), (70, 210, 120)


class Arene27:
    """320x200. The white square moves with the arrow keys (held); red squares fall; touching one ends the
    run (the whole screen turns to a panel for a second, then the game starts again)."""

    def __init__(self, rouges=((80, 0), (200, -60)), vitesse=6., chute=5.):
        self.l, self.h, self.vitesse, self.chute = 320, 200, vitesse, chute
        self.depart = [list(r) for r in rouges]
        self.clics, self.pas, self.fins, self.image_n = [], 0, 0, 0
        self.programme, self.panneau = [], 0
        self._debut()

    def _debut(self):
        self.x, self.y = 160., 170.
        self.rouges = [list(r) for r in self.depart]

    def image(self):
        img = np.empty((self.h, self.l, 3), np.uint8)
        img[:] = FOND27
        if self.panneau:                                     # the end of a run: a light panel over everything
            img[:] = (206, 204, 214)
            img[90:110, 120:200] = (120, 30, 40)
            return img
        for rx, ry in self.rouges:
            if 0 <= ry < self.h-10:
                img[int(ry):int(ry)+10, int(rx):int(rx)+10] = ROUGE27
        img[int(self.y):int(self.y)+10, int(self.x):int(self.x)+10] = MOI27
        return img

    def obs(self, t, retour=None):
        data = jpeg(self.image(), 95)
        return SimpleNamespace(image=data, elapsed_s=t, program_left_s=0., held={"keys": [], "buttons": []},
                               last_action=retour or {"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                               frame=None, info={"width": self.l, "height": self.h, "fps": 20, "grid_frames": 4,
                                                 "remaining_s": max(0., 600.-t), "controls": "Arrow keys move.",
                                                 "description": "Stay away from the red squares."})

    def appliquer(self, action):
        """Play four frames under the action: a sequence replaces the running program, skip lets it run."""
        if action.tool == "sequence":
            self.programme = [(tuple(s["keys"]), s["duration_frames"]) for s in action.params["steps"] if s["duration_frames"]]
        elif action.tool == "press_key":
            self.programme = [((action.params["key"],), 2)]
        elif action.tool == "hold_keys":
            self.programme = [(tuple(action.params["keys"]), max(1, action.params["duration_ms"]//50))]
        elif action.tool == "click":
            self.clics.append((action.params["x"], action.params["y"]))
        for _ in range(4):
            touches = ()
            if self.programme:
                touches, reste = self.programme[0]
                self.programme[0] = (touches, reste-1)
                if reste <= 1:
                    self.programme.pop(0)
            self._image(touches)
        self.pas += 1

    def _image(self, touches):
        if self.panneau:
            self.panneau -= 1
            if not self.panneau:
                self._debut()
            return
        dx = ("ArrowRight" in touches)-("ArrowLeft" in touches)
        dy = ("ArrowDown" in touches)-("ArrowUp" in touches)
        self.x = min(self.l-12., max(2., self.x+self.vitesse*dx/4.))
        self.y = min(self.h-12., max(2., self.y+self.vitesse*dy/4.))
        for r in self.rouges:
            r[1] += self.chute/4.
            if r[1] > self.h:
                r[1] = -20.
            if abs(r[0]-self.x) < 10 and abs(r[1]-self.y) < 10:
                self.fins += 1
                self.panneau = 20
                return


def jouer27(agent, env, ticks, t0=0.):
    actions = []
    for k in range(ticks):
        t = round(t0+.2*k, 2)
        action = agent.step(env.obs(t), [])
        actions.append(action)
        env.appliquer(action)
    return actions


def agent27(env=None, **options):
    ouvrir = serveur27(**{k: options.pop(k) for k in ("acteur", "coach", "pensee") if k in options})
    agent = AgentPhase27(Client27(ouvrir=ouvrir), **options)
    return agent, ouvrir.faux


def attendre_coach(agent, delai=5.):
    if agent.coach.fil is not None:
        agent.coach.fil.join(delai)


# ---- the journal ----

def test_journal_append_only_lectures_calculees():
    j = Journal27()
    j.ajouter(1., F_ACTION27, "hold ArrowRight 400 -> 3.1%", 3.1)
    j.ajouter(2., F_ACTION27, "tap r -> 0.0%", 0.)
    j.ajouter(2., F_VAIN27, "tap r @ ab12")
    j.ajouter(5., F_SCORE27, "10", 10)
    j.ajouter(20., F_SCORE27, "$1,250", nombre27("$1,250"))
    j.ajouter(21.5, F_ACTION27, "hold ArrowLeft 300 -> 2.0%", 2.)
    j.ajouter(22., F_ECHEC27, "game over")
    j.ajouter(40., F_SCORE27, "900", 900)
    assert len(j) == 8 and j.faits[0].texte.startswith("hold ArrowRight")
    with pytest.raises(AttributeError):
        j.faits[0].texte = "rewritten"                       # a fact is never rewritten
    with pytest.raises(ValueError):
        j.ajouter(1., "?", "unknown kind")
    assert j.scores() == [(5., 10.), (20., 1250.), (40., 900.)] and j.meilleur() == 1250.
    assert j.dernier_gain() == 20. and j.progresse(25., 8.) and not j.progresse(40., 8.)
    assert not j.stagne(60.) and j.stagne(90.)
    assert j.sans_effet("ab12") == ["tap r"] and j.sans_effet("other") == [] and j.sans_effet() == ["tap r"]
    assert j.avant_echecs() == [(22., "game over", ["hold ArrowLeft 300"])]
    assert j.usage()[0] == ("hold ArrowRight 400", 1, 1) and ("tap r", 1, 0) in j.usage()
    digest = j.condense(90.)
    assert "Best score 1250" in digest and "last rise at t=20s (70 s ago)" in digest
    assert "Failure at t=22s (game over), after: hold ArrowLeft 300" in digest and "Inputs that did nothing: tap r" in digest
    assert j.etat()[3] == [5., F_SCORE27, "10", 10.] and json.dumps(j.etat())    # plain data for a script
    assert j.lignes((F_SCORE27,), n=1) == ["t=40.0 S 900 [900]"]


def test_un_jeu_sans_score_stagne_et_nombre27_lit_les_formes_usuelles():
    j = Journal27()
    j.ajouter(0., F_ACTION27, "click 500 500 -> 1.0%", 1.)
    assert j.dernier_gain() is None and j.stagne(60.) and not j.stagne(30.)
    assert "No score was ever read as a number" in j.condense(60.)
    assert [nombre27(x) for x in ("Level 3", "12/30", "1 250 pts", "?", "", None, "-4.5")] == [3., 12., 1250., None, None, None, -4.5]


def test_notes_d_echec_les_trois_dernieres_sans_doublon():
    n = Notes27()
    assert not n.noter(1., "none") and not n.noter(1., "") and n.texte(5.) == ""
    assert n.noter(10., "hit by a falling square: move sideways earlier")
    assert not n.noter(12., "hit by a falling square: move sideways earlier")
    for k in range(3):
        assert n.noter(20.+k, f"note {k}")
    texte = n.texte(30.)
    assert texte.count("\n") == 2 and "falling square" not in texte and "[8 s ago] note 2" in texte


def test_image_des_changements_et_garde_du_conseil():
    a = Image.new("RGB", (64, 40), (10, 10, 10))
    b = a.copy()
    assert image_diff27(a, b) is None and image_diff27(a, Image.new("RGB", (32, 40))) is None
    b.paste((250, 20, 20), (10, 10, 20, 20))
    d = np.asarray(image_diff27(a, b))
    assert tuple(d[15, 15]) == (250, 20, 20) and d[2, 2].max() < 40
    reduit = np.zeros((54, 96), np.float32)
    conseil = lambda **k: {"t": 2., "ops": lire21("tap Space"), "cmd": "tap Space", "cadre": None, "reduit": reduit,
                           "pris": False, **k}
    assert garde_coach27(conseil(), 3., None, reduit, ()) == ""                          # fresh advice plays
    assert garde_coach27(conseil(pris=True), 3., None, reduit, ()) == "spent"            # once only
    assert garde_coach27(conseil(), 2.+GARDE_AGE27+1., None, reduit, ()) == "stale"
    assert garde_coach27(conseil(), 3., (0, 0, 10, 10), reduit, ()) == "crop"            # written for another area
    assert garde_coach27(conseil(), 3., None, reduit+.02, ()) == "scene"                 # the scene has changed
    assert garde_coach27(conseil(), 3., None, reduit, {"tap Space"}) == "no-op"          # known to do nothing here
    assert garde_coach27(None, 3., None, reduit, ()) == "none" and garde_coach27(conseil(ops=[]), 3., None, reduit, ()) == "none"
    j = Journal27()
    j.ajouter(0., F_SCORE27, "1", 1)
    j.ajouter(2.5, F_SCORE27, "2", 2)
    assert garde_coach27(conseil(), 3., None, reduit, (), j) == "scoring"                # the player scores without it


def test_audit_aux_quarts_du_temps_seulement_si_le_score_stagne():
    j, a = Journal27(), Audit27()
    j.ajouter(0., F_ACTION27, "click 500 500 -> 1.0%", 1.)
    assert not a.du(100., 500., j) and a.faits == 0          # before the first quarter
    assert a.du(150., 450., j) and a.faits == 1              # a quarter of 600 s, nothing ever scored
    assert not a.du(160., 440., j)                           # once per mark
    j.ajouter(290., F_SCORE27, "5", 5)
    j.ajouter(295., F_SCORE27, "9", 9)
    assert not a.du(300., 300., j) and a.faits == 2          # the score just rose: no audit at the half
    assert a.du(455., 145., j) and not a.du(590., 10., j)    # stalled since 295 s; no fourth mark
    assert not Audit27().du(300., None, j)                   # a game that does not say how long it lasts
    assert AUDIT_PARTS27 == (.25, .5, .75)


# ---- the client: what leaves for the server ----

def test_acteur_glouton_par_defaut_et_reglages_natifs_sur_demande():
    ouvrir = serveur27()
    image = Image.new("RGB", (64, 40))
    assert Client27(ouvrir=ouvrir).demander("sys", [image], "txt", ACTEUR_JETONS27, ligne=True) == "hold ArrowRight 300"
    corps = ouvrir.faux.corps[-1]
    assert corps["temperature"] == 0. and corps["top_k"] == 1 and "presence_penalty" not in corps
    assert corps["chat_template_kwargs"] == {"enable_thinking": False} and corps["stop"] == ["\n"]
    assert corps["max_tokens"] == ACTEUR_JETONS27 == 96
    natif = Client27(ouvrir=ouvrir, echantillon={"temperature": .7, "top_p": .8, "top_k": 20, "presence_penalty": 1.5})
    natif.demander("sys", [image], "txt", ACTEUR_JETONS27, ligne=True)
    corps = ouvrir.faux.corps[-1]
    assert (corps["temperature"], corps["top_p"], corps["top_k"], corps["presence_penalty"]) == (.7, .8, 20, 1.5)
    assert corps["chat_template_kwargs"] == {"enable_thinking": False}
    assert natif.compte["actor_appels"] == 1 and natif.compte["actor_tronques"] == 0


def test_coach_pense_a_l_effort_demande_et_garde_sa_conversation():
    ouvrir = serveur27()
    client, conv, image = Client27(ouvrir=ouvrir), Conversation27(), Image.new("RGB", (64, 40))
    for effort in ("medium", "low", "xhigh"):
        sortie = client.converser(conv, COACH27, [image], "what now?", 700, effort=effort)
        corps = ouvrir.faux.corps[-1]
        assert corps["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True,
                                                 "reasoning_effort": effort}
        assert corps["max_tokens"] == PENSEE27[effort]+700 and "stop" not in corps      # thinking is never cut short
        assert sortie["texte"].startswith("STATE: playing") and not sortie["repli"] and sortie["pensee"] > 0
    assert conv.tours == 3 and len(conv.messages) == 6
    dernier = ouvrir.faux.corps[-1]["messages"]
    assert [m["role"] for m in dernier] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert dernier[2]["reasoning_content"] == "I look at the screen." and dernier[2]["content"].startswith("STATE")
    assert PENSEE27["low"] < PENSEE27["medium"] < PENSEE27["xhigh"]
    assert client.compte["coach_appels"] == 3 and client.compte["coach_cache"] == 1800


def test_coach_qui_deborde_est_redemande_sans_pensee_et_serveur_qui_refuse_le_champ():
    ouvrir = serveur27()
    client, conv, image = Client27(ouvrir=ouvrir), Conversation27(), Image.new("RGB", (64, 40))
    ouvrir.faux.fins = ["length"]                            # the thinking used the whole budget
    sortie = client.converser(conv, COACH27, [image], "what now?", 700)
    court = ouvrir.faux.corps[-1]
    assert sortie["repli"] and sortie["texte"].startswith("STATE: playing") and client.compte["coach_replis"] == 1
    assert court["chat_template_kwargs"]["enable_thinking"] is False and court["max_tokens"] == 700
    assert "YOUR ANALYSIS SO FAR" in court["messages"][-1]["content"][-1]["text"]
    assert conv.tours == 1 and "YOUR ANALYSIS" not in conv.messages[0]["content"][-1]["text"]
    ouvrir.faux.refuser_pensee = True                        # the server will not take reasoning_content back
    sortie = client.converser(conv, COACH27, [image], "and now?", 700)
    assert conv.pensee_dans_texte and conv.tours == 2 and sortie["texte"].startswith("STATE")
    assert conv.messages[1]["content"].startswith("<think>\n") and "reasoning_content" not in conv.messages[1]
    assert conv.messages[3]["content"].startswith("<think>\n")


def test_conversation_coupee_garde_les_derniers_echanges_et_le_condense():
    conv = Conversation27()
    image = {"type": "image_url", "image_url": {"url": "data:x"}}
    for k in range(6):
        conv.ajouter({"role": "user", "content": [image, {"type": "text", "text": f"turn {k}"}]}, f"reply {k}", "why", 9000*(k+1))
    assert conv.jetons == 54000 >= CONVO_COUPE27 and conv.couper("BRIEF + JOURNAL")
    assert len(conv.messages) == 2*CONVO_GARDE27 and conv.coupes == 1 and conv.jetons == 0
    textes = [p["text"] for m in conv.messages if m["role"] == "user" for p in m["content"] if p["type"] == "text"]
    assert textes[0].startswith("BRIEF + JOURNAL\n\nturn 3") and textes[1:] == ["turn 4", "turn 5"]
    images = [sum(p["type"] == "image_url" for p in m["content"]) for m in conv.messages if m["role"] == "user"]
    assert images == [0, 0, 1]                               # pictures only in the last exchange
    assert conv.messages[-1]["reasoning_content"] == "why" and not conv.couper("again")


# ---- the loop ----

def test_boucle_acteur_coach_journal_et_notes():
    env = Arene27(rouges=())
    agent, faux = agent27()
    try:
        jouer27(agent, env, 12)
        attendre_coach(agent)
        jouer27(agent, env, 6, t0=2.4)
        stats = agent.statistiques
        assert faux.roles.count("coach") == 1 and faux.roles.count("actor") >= 3
        assert stats["coach27_reponses"] == 1 and agent.conversation.tours == 1
        assert agent.notes.startswith("SCREEN: a field with things") and "PLAN: go right" in agent.notes
        assert agent.journal27.scores() == [(0., 10.)] and agent.journal27.compte[F_COACH27] == 1
        assert agent.journal27.compte[F_ACTION27] >= 3 and env.x > 170        # the player's programs played
        acteur = [c for c, r in zip(faux.corps, faux.roles) if r == "actor"][-1]
        texte = acteur["messages"][1]["content"][-1]["text"]
        assert "NOTES from your coach:" in texte and "Recent inputs" in texte
        images = [p for p in acteur["messages"][1]["content"] if p["type"] == "image_url"]
        assert len(images) == 2 and "previous reply" in texte                  # two frames: before and now
        coach = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][0]
        assert coach["chat_template_kwargs"]["reasoning_effort"] == "medium"
        assert "Brief: Stay away from the red squares." in coach["messages"][1]["content"][-1]["text"]
        bilan = agent.bilan27()
        assert bilan["client"]["actor_tronques"] == 0 and bilan["conversation"]["tours"] == 1 and bilan["faits"] >= 5
    finally:
        agent.fermer()


def test_echec_note_par_le_coach_puis_montre_a_l_acteur_et_image_d_avant_rupture():
    reponses = iter([COACH_JOUE, COACH_JOUE.replace("STATE: playing", "STATE: over").replace(
        "REFLECT: none", "REFLECT: a red square fell on me: step aside when one is above")])
    env = Arene27(rouges=tuple((x, 100) for x in range(0, 320, 14)), chute=8.)        # a row no place escapes
    agent, faux = agent27(coach=lambda corps: next(reponses, COACH_JOUE), acteur="wait 300")
    try:
        jouer27(agent, env, 40)                              # the square falls on the player: a panel, a restart
        attendre_coach(agent)
        jouer27(agent, env, 45, t0=8.)
        attendre_coach(agent)
        jouer27(agent, env, 4, t0=17.)
        assert env.fins >= 1 and agent.statistiques["ruptures27"] >= 1
        assert agent.statistiques["notes_echec27"] == 1 and agent.statistiques["echecs27"] == 1
        assert agent.journal27.compte[F_NOTE27] == 1 and agent.journal27.compte[F_ECHEC27] == 1
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        second = coachs[1]["messages"][-1]["content"]
        assert any("The screen changed completely" in p.get("text", "") for p in second)
        assert sum(p["type"] == "image_url" for p in second) >= 3             # before the break, now, changes
        acteur = [c for c, r in zip(faux.corps, faux.roles) if r == "actor"][-1]["messages"][1]["content"][-1]["text"]
        assert "LESSONS from earlier failures in this game:" in acteur and "step aside when one is above" in acteur
        assert agent.etat_coach in ("over", "playing")
    finally:
        agent.fermer()


def test_mode_tours_seul_le_coup_du_coach_joue_et_refus_sans_souris():
    tours = COACH_JOUE.replace("MODE: live", "MODE: turns").replace("ACT: hold ArrowRight 400", "ACT: click 500 500")
    env = Arene27(rouges=())
    agent, faux = agent27(coach=tours)
    try:
        jouer27(agent, env, 3)
        attendre_coach(agent)
        avant = faux.roles.count("actor")
        actions = jouer27(agent, env, 12, t0=.6)
        assert agent.tour and agent.statistiques["tours27"] == 1 and agent.statistiques["coups_tour27"] >= 1
        assert faux.roles.count("actor") == avant            # the fast player is silent in turns mode
        assert len(env.clics) >= 1 and all(abs(x-160) <= 2 and abs(y-100) <= 2 for x, y in env.clics)
        assert any(a.meta.get("phase21") == "tour: wait" for a in actions)
        attendre_coach(agent)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        assert len(coachs) >= 2 and coachs[1]["chat_template_kwargs"]["reasoning_effort"] == "low"
        assert "MODE turns: only your ACT lines play" in coachs[1]["messages"][-1]["content"][-1]["text"]
        faux.coach = COACH_JOUE                              # the coach now says live: the player is back
        jouer27(agent, env, 30, t0=3.)
        attendre_coach(agent)
        jouer27(agent, env, 3, t0=9.)
        assert not agent.tour and faux.roles.count("actor") > avant
    finally:
        agent.fermer()
    clavier = COACH_JOUE.replace("MODE: live", "MODE: turns")                  # a move made with keys: played live
    agent, faux = agent27(coach=clavier)
    try:
        jouer27(agent, Arene27(rouges=()), 3)
        attendre_coach(agent)
        jouer27(agent, Arene27(rouges=()), 3, t0=.6)
        assert not agent.tour and agent.statistiques["tours_refuses27"] == 1
    finally:
        agent.fermer()


def test_conseil_du_coach_joue_quand_l_acteur_est_coince_une_seule_fois():
    env = Arene27(rouges=())
    agent, faux = agent27(acteur="wait 200")                 # the player does nothing: the screen freezes
    try:
        actions = jouer27(agent, env, 2)
        attendre_coach(agent)
        actions += jouer27(agent, env, 16, t0=.4)
        joues = [a for a in actions if a.meta.get("phase21", "").startswith("coach: hold ArrowRight 400")]
        assert len(joues) == 1 and agent.statistiques["conseils_joues27"] == 1 and env.x > 161
        assert agent.conseil is None or agent.conseil["pris"]
    finally:
        agent.fermer()


def test_conseil_ignore_quand_la_scene_a_change_ou_qu_il_est_vieux():
    env = Arene27(rouges=())
    agent, faux = agent27(acteur="wait 200")
    try:
        jouer27(agent, env, 1)
        attendre_coach(agent)
        agent.step(env.obs(.2), [])                          # the reply is read: a command waits
        assert agent.conseil is not None and not agent.conseil["pris"]
        agent.conseil["t"] -= GARDE_AGE27+5.                 # as if it had been asked long ago
        jouer27(agent, env, 10, t0=.4)
        assert agent.statistiques["conseils_joues27"] == 0 and agent.conseils_ignores["stale"] >= 1
    finally:
        agent.fermer()


def test_sondes_aveugles_retenues_hors_menu_apres_les_premieres_secondes():
    agent, _ = agent27()
    try:
        agent.fige = 6
        assert agent._sonde_permise(5.)                      # free in the first seconds
        assert not agent._sonde_permise(40.) and agent.statistiques["sondes_retenues27"] == 1
        agent.etat_coach, agent.etat_coach_t = "menu", 35.
        assert agent._sonde_permise(40.)                     # the coach reads a menu
        agent.etat_coach, agent.fige = "playing", 64
        assert agent._sonde_permise(200.)                    # frozen for very long
    finally:
        agent.fermer()


def test_audit_demande_au_quart_du_temps_avec_le_condense_du_journal():
    env = Arene27(rouges=())
    sans_score = COACH_JOUE.replace("SCORE: 10", "SCORE: ?")
    agent, faux = agent27(coach=sans_score)
    try:
        jouer27(agent, env, 3)
        attendre_coach(agent)
        jouer27(agent, env, 3, t0=150.)                      # a quarter of the 600 s, no score ever read
        attendre_coach(agent)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        assert agent.statistiques["audits27"] == 1
        texte = coachs[-1]["messages"][-1]["content"][-1]["text"]
        assert "AUDIT: the score has stopped rising" in texte and "Journal of this game:" in texte
        assert coachs[-1]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    finally:
        agent.fermer()


def test_reponse_du_coach_trop_vieille_ecartee_et_erreur_comptee():
    env = Arene27(rouges=())
    agent, faux = agent27()
    try:
        jouer27(agent, env, 1)
        attendre_coach(agent)
        agent.step(env.obs(.2+COACH_PERIME27+1.), [])
        assert agent.statistiques["coach27_perimes"] == 1 and agent.statistiques["coach27_reponses"] == 0
        assert COACH_PERIME27 > COACH_ECART21                # a thinking reply may take longer than one period
    finally:
        agent.fermer()


# ---- a tile world goes to the tile agent, anything else stays ----

def obs_tuiles27(env, t):
    data = jpeg(env.image(), 95)
    return SimpleNamespace(image=data, elapsed_s=t, program_left_s=0., held={"keys": [], "buttons": []},
                           last_action={"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                           frame=None, info={"width": env.image().shape[1], "height": env.image().shape[0], "fps": 20,
                                             "grid_frames": 4, "remaining_s": max(0., 600.-t),
                                             "controls": "Arrow keys move one tile.",
                                             "description": "Collect what scores and avoid what hurts."})


def test_monde_de_tuiles_remis_a_l_agent_des_tuiles_puis_garde():
    env = MondeTuiles([["##########", "#@......g#", "#.######.#", "#g......g#", "##########"]], tuile=24, marge=(16, 40))
    coach = "STATE: playing\nPLAN: Reach what scores."
    agent, faux = agent27(coach=coach, acteur="wait 150")
    try:
        def jouer(debut, n):
            for k in range(debut, debut+n):
                action = agent.step(obs_tuiles27(env, round(.2*k, 2)), [])
                if action.tool == "press_key" and action.params["key"] in env.sens:
                    env.appuyer(action.params["key"])

        jouer(0, 120)
        stats = agent.statistiques
        assert stats["grille_remises27"] == 1 and stats["grille_trames27"] >= 2
        assert agent.delegue is not None and agent.delegue_etat == "proprietaire" and agent.delegue_pas >= 3
        assert agent.bilan27()["delegue"]["joueur"] and agent.bilan27()["delegue"]["paliers"].get("P3", 0) >= 3
        assert env.points == 3 and stats["pas_delegue27"] > 100               # the tile walk took everything
        acteurs = faux.roles.count("actor")
        jouer(120, int(GRILLE_OISIVE27/.2)+20)               # nothing is left to walk to: the game is taken back
        assert agent.delegue is None and stats["grille_rendues27"] == 1 and agent.grille_prouvee
        assert agent.bilan27()["delegue"]["raison"] == "the tile walk stopped acting"
        jouer(400, 6)
        assert faux.roles.count("actor") > acteurs           # the player of this loop plays again
    finally:
        agent.fermer()


def test_jeu_sans_tuiles_jamais_remis_et_essai_rendu_quand_rien_ne_marche_les_cases():
    env = Arene27(rouges=((80, 0),))
    agent, _ = agent27()
    try:
        jouer27(agent, env, 60)
        assert agent.statistiques["grille_remises27"] == 0 and agent.delegue is None
        assert agent.statistiques["grille_essais27"] >= 1
    finally:
        agent.fermer()
    # a tiled picture that is not a game of tiles: the tile agent gets its trial, then the game is taken back
    env = MondeTuiles([["##########", "#........#", "#...###..#", "#...#@#..#", "#...###..#", "##########"]], tuile=24,
                      marge=(16, 40))                        # (what the keys would move is walled in)
    agent, faux = agent27(coach="STATE: playing\nPLAN: Look around.", acteur="wait 150")
    try:
        for k in range(int((GRILLE_ESSAI_S27+8.)/.2)):
            agent.step(obs_tuiles27(env, round(.2*k, 2)), [])
        assert agent.statistiques["grille_remises27"] == 1 and agent.statistiques["grille_rendues27"] == 1
        assert agent.delegue is None and agent.grille_close and agent.bilan27()["delegue"]["raison"]
        avant = faux.roles.count("actor")
        agent.step(obs_tuiles27(env, GRILLE_ESSAI_S27+9.), [])
        agent.step(obs_tuiles27(env, GRILLE_ESSAI_S27+9.2), [])
        assert agent.delegue is None and agent.statistiques["grille_remises27"] == 1    # never handed twice
    finally:
        agent.fermer()


def test_jeu_a_la_souris_seule_jamais_remis_au_marcheur_de_tuiles():
    assert directions27("WASD or the arrow keys move.") and directions27("W, A, S, D move one cell.")
    assert directions27("A/D or the left/right arrows move one lane.") and directions27("") and directions27(None)
    assert not directions27("Mouse: click a card to buy it.") and not directions27("Press Space to jump.")
    env = MondeTuiles([["##########", "#@......g#", "#.######.#", "#g......g#", "##########"]], tuile=24, marge=(16, 40))
    agent, _ = agent27(coach="STATE: playing\nPLAN: Reach what scores.", acteur="wait 150")
    try:
        for k in range(80):
            obs = obs_tuiles27(env, round(.2*k, 2))
            obs.info["controls"] = "Mouse: click a tile to walk to it."
            agent.step(obs, [])
        stats = agent.statistiques
        assert stats["grille_souris27"] == 1 and stats["grille_essais27"] == 0 and stats["grille_remises27"] == 0
        assert agent.delegue is None and not agent.directions
    finally:
        agent.fermer()


def test_marche_prouvee_d_un_seul_pas_rendue_au_delai_de_l_essai_pas_au_long():
    env = MondeTuiles([["##########", "#........#", "#...###..#", "#...#@#..#", "#...###..#", "##########"]], tuile=24,
                      marge=(16, 40))
    agent, _ = agent27(coach="STATE: playing\nPLAN: Look around.", acteur="wait 150")
    try:
        k = 0
        while agent.delegue is None and k < 60:
            agent.step(obs_tuiles27(env, round(.2*k, 2)), [])
            k += 1
        assert agent.delegue is not None and agent.delegue_etat == "essai"
        t0 = round(.2*k, 2)
        agent.delegue_etat, agent.delegue_pas, agent.delegue_vif_t = "proprietaire", 1, t0    # one step, then none
        assert GRILLE_SUR27 > 1 and GRILLE_ESSAI_S27 < GRILLE_OISIVE27
        for j in range(int((GRILLE_ESSAI_S27-1.)/.2)):
            agent.step(obs_tuiles27(env, round(t0+.2*j, 2)), [])
        assert agent.delegue is not None                     # still within the trial's patience
        for j in range(12):
            agent.step(obs_tuiles27(env, round(t0+GRILLE_ESSAI_S27-1.+.2*j, 2)), [])
        assert agent.delegue is None and agent.bilan27()["delegue"]["raison"] == "the tile walk stopped acting"
    finally:
        agent.fermer()


def test_pensee_qui_deborde_deux_fois_de_suite_est_sautee_trois_appels_puis_reprise():
    env = Arene27(rouges=())
    agent, faux = agent27()
    faux.fins = ["length", "stop", "length", "stop"]         # two calls whose thinking used the whole budget
    try:
        for k in range(7):
            jouer27(agent, env, 2, t0=round(k*(COACH_ECART21+1.), 2))
            attendre_coach(agent)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        pense = [c["chat_template_kwargs"]["enable_thinking"] for c in coachs]
        repris = ["YOUR ANALYSIS SO FAR" in c["messages"][-1]["content"][-1]["text"] for c in coachs]
        assert pense[:8] == [True, False, True, False, False, False, False, True], pense
        assert repris[:8] == [False, True, False, True, False, False, False, False]
        assert coachs[4]["max_tokens"] == 700 and "reasoning_effort" not in coachs[4]["chat_template_kwargs"]
        stats = agent.statistiques
        assert stats["coach27_replis"] == 2 and stats["coach27_directs"] == SANS_PENSEE27 == 3
        assert PENSEE_RATEE27 == 2 and agent.client.compte["coach_directs"] == 3
        jouer27(agent, env, 2, t0=round(7*(COACH_ECART21+1.), 2))
        assert agent.pensee_ratee == 0 and agent.sans_pensee == 0             # a thinking that answered: back to normal
    finally:
        agent.fermer()


def test_reponse_faite_de_separateurs_seuls_est_une_reponse_vide_pas_une_erreur():
    assert lire27(";") == [] and lire27(" ; | ") == [] and lire27("") == []
    assert [o.touches for o in lire27("tap Space; hold ArrowLeft 200")] == [("Space",), ("ArrowLeft",)]
    with pytest.raises(IndexError):
        lire21(";")                                          # the reader of Phase 21, left as it is
    env = Arene27(rouges=())
    reponses = iter(["hold ArrowRight 300", ";", ";", "hold ArrowRight 300"])
    agent, faux = agent27(acteur=lambda corps: next(reponses, "hold ArrowRight 300"))
    try:
        actions = jouer27(agent, env, 14)
        assert not any(a.meta.get("phase21") == "erreur" for a in actions)
        assert agent.statistiques["vides21"] == 2 and agent.statistiques["macros_strictes"] >= 2
        assert agent.erreurs_vlm == []                       # counted as empty replies, the game goes on
    finally:
        agent.fermer()


def test_coach_averti_que_le_journal_montre_les_entrees_du_joueur():
    env = Arene27(rouges=())
    agent, faux = agent27()
    try:
        jouer27(agent, env, 3)
        attendre_coach(agent)
        coach = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][0]
        texte = coach["messages"][-1]["content"][-1]["text"]
        assert "Recent inputs (oldest first; in live mode they are what the fast player or a controller sent, not your ACT" in texte
    finally:
        agent.fermer()


def test_grille_non_tracee_refusee_et_grille_tracee_acceptee():
    from agent.grille26 import Trame26b
    tuiles = MondeTuiles([["##########", "#@......g#", "#.######.#", "#g......g#", "##########"]], tuile=24, marge=(16, 40))
    gris = np.asarray(Image.fromarray(tuiles.image()).convert("L"))
    assert trame_tracee27(gris, Trame26b(24., 24., 16., 40., 5, 10, "fft"))
    vide = np.asarray(Image.fromarray(Arene27(rouges=((80, 60), (200, 90))).image()).convert("L"))
    assert not trame_tracee27(vide, Trame26b(10., 10., 0., 0., 20, 32, "fft"))    # edges of two small things only


# ---- controllers: checked, apart, shadowed, guarded ----

CONTROLE_FUITE = '''def control(s):
    p = s.me or s.nearest(s.find((240, 240, 232), tol=30), 500, 800)
    rouges = [r for r in s.find((220, 50, 60), tol=40) if not r.static]
    if not p or not rouges:
        return 'hold ArrowLeft 200'
    r = s.nearest(rouges, p.x, p.y)
    s.mem['n'] = s.mem.get('n', 0)+1
    return 'hold ArrowLeft 200' if r.x > p.x else 'hold ArrowRight 200'
'''


def test_source27_lit_le_champ_code():
    assert source27("PLAN: go\nMODE: live") is None
    assert source27("ACT: tap Space\nCODE: none") == "none" and source27("CODE: keep") == "keep"
    reponse = "ACT: hold ArrowLeft\nCODE:\n```python\ndef control(s):\n    return 'tap Space'\n```\n"
    assert source27(reponse) == "def control(s):\n    return 'tap Space'"


@pytest.mark.parametrize("source, raison", [
    ("import os\ndef control(s):\n    return ''", "Import"),
    ("def control(s):\n    while True:\n        pass", "While"),
    ("def control(s):\n    return s.__class__", "unknown attribute"),
    ("def control(s):\n    return open('x')", "unknown name"),
    ("def control(s):\n    return eval('1')", "unknown name"),
    ("def control(s):\n    return getattr(s, 'mem')", "unknown name"),
    ("def control(s):\n    return '__import__'", "forbidden text"),
    ("x = 1\ndef control(s):\n    return ''", "define only functions"),
    ("def other(s):\n    return ''", "define only functions"),
    ("def control(s, t):\n    return ''", "define only functions"),
    ("def control(s):\n    return (lambda: 1)()", "Lambda"),
    ("def control(s):\n  return ''\n"+"# pad\n"*10+"def f(s):\n    return "+"'"+"x"*3100+"'", "too long"),
    ("def control(s)\n    return ''", "syntax error"),
])
def test_valider27_refuse_ce_qui_n_est_pas_un_controleur_simple(source, raison):
    with pytest.raises(ValueError, match=raison):
        valider27(source)


def test_valider27_accepte_un_controleur_et_retire_commentaires_et_import_math():
    source = valider27("import math\n# aim\n"+CONTROLE_FUITE+"\ndef aide(a, b):\n    return math.hypot(a, b)\n")
    assert source.startswith("def control(s):") and "import" not in source and "# aim" not in source


def test_choses_suivi_et_joueur_reconnu_par_ses_touches():
    env = Arene27(rouges=((20, 20), (290, 60)), chute=3.)    # (they fall well away from where the player goes)
    suivi = Suivi27()
    commandes = ["hold ArrowRight 200"]*8+["hold ArrowLeft 200"]*8+["hold ArrowUp 200"]*6+["hold ArrowRight 200"]*6
    for k, cmd in enumerate(commandes):
        env.programme = [(tuple(lire21(cmd)[0].touches), 4)]
        env.appliquer(SimpleNamespace(tool="skip", params={}))
        etat = suivi.voir(vue27(Image.fromarray(env.image())), round(.2*(k+1), 2), cmd)
    couleurs = {tuple(c[5:8]) for c in etat["choses"]}
    assert len(etat["choses"]) == 3 and any(c[0] > 200 for c in couleurs) and suivi.moi is not None
    moi = etat["choses"][etat["moi"]]
    assert moi[5] > 200 and moi[6] > 200 and abs(moi[0]-env.x*999/319) < 40      # the white square, where it is
    rouges = [c for c in etat["choses"] if c[5] > 180 and c[6] < 100]
    assert len(rouges) == 2 and all(c[9] > 20 for c in rouges) and not any(c[10] for c in rouges)    # falling, not static
    assert "THE PLAYER" in suivi.decrire(5.6) and direction27("hold a+Space 300") == (-1, 0)
    assert choses27(np.zeros((40, 64, 3), np.uint8)) == []


def test_bac27_execute_a_part_compte_les_lignes_et_tue_ce_qui_traine():
    bac = Bac27()
    try:
        etat = {"choses": [[500, 800, 30, 50, 100, 240, 240, 232, 0., 0., 0], [520, 300, 30, 50, 100, 220, 50, 60, 0., 60., 0]],
                "moi": 0, "t": 1.}
        assert bac.echanger({"code": valider27(CONTROLE_FUITE)}, delai=5.) == (True, {"ok": True})
        ok, reponse = bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)
        assert ok and reponse["cmd"] == "hold ArrowLeft 200" and reponse["trace"][0] == ["find", [220, 50, 60], 1]
        boucle = "def control(s):\n    n = 0\n    for i in range(10000000):\n        n += i\n    return 'tap Space'"
        assert bac.echanger({"code": valider27(boucle)}, delai=5.)[0]
        ok, raison = bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)
        assert not ok and "too many lines" in raison         # the call counts its own lines
        assert bac.echanger({"etat": etat, "lignes": 10**9}, delai=APPEL_MAX_S27) == (False, "timeout")
        assert not bac.vivant() and bac.compte["tues"] == 1  # an overstaying call kills the interpreter
        faux = "def control(s):\n    return 12"
        assert bac.echanger({"code": valider27(faux)}, delai=5.)[0] and bac.compte["demarrages"] == 2
        ok, raison = bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)
        assert not ok and "TypeError" in raison
        if sys.platform != "win32":
            assert bac.rlimit == 384*1024*1024               # the address space is capped where the system allows
    finally:
        bac.fermer()


def _pilotage_arene(rouges=((150, 0), (60, -80))):
    env = Arene27(rouges=rouges, chute=4.)
    pilotage = Pilotage27()
    t = 0.
    for k in range(30):                                      # six seconds seen before the coach's code arrives
        t = round(.2*k, 2)
        pilotage.voir(Image.fromarray(env.image()), None, t, "hold ArrowRight 200" if k % 8 < 4 else "hold ArrowLeft 200")
        env.programme = [(("ArrowRight",) if k % 8 < 4 else ("ArrowLeft",), 4)]
        env.appliquer(SimpleNamespace(tool="skip", params={}))
    return env, pilotage, t


def _avancer(env, pilotage, t, n, **garde):
    """n decisions: the frame is seen, the controllers are called, what the live one says is played."""
    sorties = []
    for k in range(1, n+1):
        t2 = round(t+.2*k, 2)
        pilotage.voir(Image.fromarray(env.image()), None, t2, None)
        commande, evenement = pilotage.pas(t2, garde.get("rupture", False), garde.get("refus", False), garde.get("menu", False))
        sorties.append((round(t2-t, 2), pilotage.etat_pilote, commande, evenement))
        if commande:
            env.programme = [(tuple(lire21(commande)[0].touches), 4)]
        env.appliquer(SimpleNamespace(tool="skip", params={}))
    return sorties, round(t+.2*n, 2)


def test_controleur_rejoue_sur_cinq_secondes_puis_en_ombre_cinq_secondes_puis_joue():
    env, pilotage, t = _pilotage_arene()
    try:
        assert pilotage.recevoir(CONTROLE_FUITE, t) and pilotage.etat_pilote == "ombre" and not pilotage.joue
        assert "replayed on 25 states" in pilotage.dernier_evenement() and OMBRE_S27 == 10. and OMBRE_VIF_S27 == 5.
        vus, t2 = _avancer(env, pilotage, t, 40)
        ombre = [v for v in vus if v[0] < OMBRE_VIF_S27-.01]
        assert all(v[2] is None for v in ombre) and all(v[1] == "ombre" for v in ombre)    # it watches, it does not act
        assert pilotage.joue and pilotage.compte["lances"] == 1 and pilotage.essai is None, pilotage.evenements
        assert 24 <= pilotage.compte["appels_ombre"] <= 26 and any(v[2] for v in vus if v[0] > OMBRE_VIF_S27)
        assert "goes live after 25 replayed states and 25 shadow calls" in " ".join(pilotage.evenements)
        bilan = pilotage.bilan()
        assert bilan["appel_ms"]["p90"] <= LENT_MS27 and bilan["compte"]["pas"] >= 1
        assert 0. <= bilan["appel_ms"]["part_sous_cible"] <= 1. and CIBLE_MS27 == 5. and LENT_MS27 == 25.
        assert "CONTROLLER: yours has played" in pilotage.brief(t2) and "recent calls" in pilotage.brief(t2)
    finally:
        pilotage.fermer()


def test_nouvelle_version_testee_a_cote_de_celle_qui_joue_sans_l_interrompre():
    env, pilotage, t = _pilotage_arene(rouges=((20, 0), (290, -80)))
    try:
        assert pilotage.recevoir(CONTROLE_FUITE, t)
        _, t = _avancer(env, pilotage, t, 30)
        assert pilotage.joue and pilotage.source == valider27(CONTROLE_FUITE)
        neuf = CONTROLE_FUITE.replace("'hold ArrowLeft 200' if r.x > p.x else 'hold ArrowRight 200'",
                                      "'hold ArrowLeft 300' if r.x > p.x else 'hold ArrowRight 300'")
        appels = pilotage.appels
        assert pilotage.recevoir(neuf, t) and pilotage.joue and pilotage.essai is not None      # both are alive
        assert "A newer version is under test" in pilotage.brief(t) and "yours has played" in pilotage.brief(t)
        vus, t = _avancer(env, pilotage, t, 12)
        assert pilotage.appels >= appels+10 and any(v[2] for v in vus)       # the old one played all along
        assert all("300" not in (v[2] or "") for v in vus) and pilotage.essai is not None
        assert not pilotage.recevoir(neuf, t) and pilotage.essai["appels"] == 12   # the same version again: no restart
        vus, t = _avancer(env, pilotage, t, 20)
        assert pilotage.source == valider27(neuf) and pilotage.compte["lances"] == 2 and pilotage.joue
        assert any("300" in (v[2] or "") for v in vus)                        # the new one plays now
        # a version the checker refuses changes nothing, and the coach is told why even while one plays
        assert not pilotage.recevoir("def control(s):\n    p = type('P', (), {'x': 1})()\n    return ''", t)
        assert pilotage.joue and pilotage.source == valider27(neuf)
        assert "Your last CODE did not make it: refused before running: unknown name: type" in pilotage.brief(t)
        # a version that fails its replay or its shadow is dropped alone
        assert not pilotage.recevoir("def control(s):\n    return s.me.x", t) and pilotage.joue
        assert "failed its replay" in pilotage.note
    finally:
        pilotage.fermer()


def test_garde_rend_la_main_dans_la_meme_decision_puis_keep_reprend():
    for raison, garde in (("scene break", {"rupture": True}), ("refused input", {"refus": True}), ("menu", {"menu": True})):
        env, pilotage, t = _pilotage_arene()
        try:
            assert pilotage.recevoir(CONTROLE_FUITE, t)
            _, t = _avancer(env, pilotage, t, 30)
            assert pilotage.joue
            appels = pilotage.bac.compte["appels"]
            vus, t = _avancer(env, pilotage, t, 1, **garde)
            assert vus[0][2] is None and vus[0][3] == f"handed back: {raison}" and not pilotage.actif()
            assert pilotage.bac.compte["appels"] == appels   # the guard runs before any call: it costs nothing
            assert pilotage.source is not None and f"paused (handed back: {raison})" in pilotage.brief(t)
            assert pilotage.recevoir("keep", t) is False and pilotage.joue and pilotage.compte["reprises"] == 1
            vus, t = _avancer(env, pilotage, t, 3)
            assert pilotage.joue and pilotage.appels >= 3    # resumed without a new test
        finally:
            pilotage.fermer()


def test_controleur_ecarte_au_rejeu_a_l_essai_et_quand_l_ecran_se_fige():
    env, pilotage, t = _pilotage_arene()
    try:
        assert not pilotage.recevoir("def control(s):\n    return s.me.x", t)            # s.me is None: it fails its replay
        assert "failed its replay" in pilotage.note and not pilotage.actif() and pilotage.veut_code()
        assert not pilotage.recevoir("def control(s):\n    return 'fly up'", t) and "returned no command" in pilotage.note
        assert not pilotage.recevoir("import os", t) and pilotage.note.startswith("refused before running:")
        assert not pilotage.recevoir("def control(s):\n    return 'click nan 300'", t) and "non-finite" in pilotage.note
        assert pilotage.recevoir("def control(s):\n    return ''", t)                     # it answers: it gets its test
        _, t = _avancer(env, pilotage, t, 30)
        assert not pilotage.actif() and "never returned a command" in pilotage.note      # dropped after its test
        fragile = "def control(s):\n    s.mem['n'] = s.mem.get('n', 0)+1\n    return 'tap Space' if s.mem['n'] < 8 else s.nope"
        assert not pilotage.recevoir(fragile, t) and "unknown attribute" in pilotage.note
        assert pilotage.recevoir(CONTROLE_FUITE, t)
        _, t = _avancer(env, pilotage, t, 30)
        assert pilotage.joue
        fige = Image.fromarray(env.image())
        sorties = []
        for k in range(1, 12):                               # the same frame again and again: the game stopped
            pilotage.voir(fige, None, round(t+.2*k, 2), None)
            sorties.append(pilotage.pas(round(t+.2*k, 2), False, False, False))
        assert not pilotage.joue and sorties[-1][0] is None
        assert any(e == "handed back: the screen stopped moving" for _, e in sorties)
        assert pilotage.recevoir("none", t+20.) is False and pilotage.source is None and not pilotage.actif()
    finally:
        pilotage.fermer()


def test_agent_complet_recoit_un_controleur_du_coach_et_le_laisse_jouer():
    code = COACH_JOUE+"\nCODE:\n```python\n"+CONTROLE_FUITE+"```\n"
    env = Arene27(rouges=((150, 0), (60, -80)), chute=4.)
    agent, faux = agent27(coach=code, pilotes=True, bouclier=True, grille=False)
    try:
        jouer27(agent, env, 2)
        attendre_coach(agent)
        actions = jouer27(agent, env, 80, t0=.4)
        attendre_coach(agent)
        stats = agent.statistiques
        assert stats["pilotes_recus27"] >= 1 and stats["pilotes_lances27"] == 1
        assert agent.pilotage.compte["lances"] == 1 and stats["pas_pilote27"] >= 5
        assert any(a.meta.get("phase21", "").startswith("pilote: hold Arrow") for a in actions)
        systeme = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][0]["messages"][0]["content"]
        assert "def control(s)" in systeme and "CODE: none, keep, or a controller" in systeme
        texte = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]["messages"][-1]["content"][-1]["text"]
        assert "THINGS in the game area" in texte and "CONTROLLER:" in texte
        assert agent.bilan27()["pilotage"]["compte"]["appels"] >= 50
    finally:
        agent.fermer()
    assert COACH27.count("CODE") == 0                        # the clean arm's coach is never told about controllers


# ---- the shield ----

def test_barriere_franchie_exactement_quand_le_contact_est_a_moins_de_0_4_s():
    moi = (500., 500., 0., 0., 20., 20.)
    chose = lambda d, v: (500.+d, 500., -v, 0., 20., 20.)    # a thing d away, coming at v per second
    h, rapproche, vers = ecart27(moi, chose(132., 100.))
    assert h == pytest.approx(100.) and rapproche == pytest.approx(100.) and vers == (1., 0.)
    assert alarmes27(moi, [chose(132., 100.)]) == []                               # contact in 1.0 s
    assert alarmes27(moi, [chose(132., 240.)]) == []                               # 0.417 s: still outside
    assert alarmes27(moi, [chose(132., 260.)])[0] == (pytest.approx(100./260.), 0)  # 0.385 s: crossed
    assert alarmes27(moi, [chose(132., -300.)]) == []                              # going away
    assert alarmes27(moi, [chose(30., 0.)])[0][0] == 0.                            # already in contact
    assert 1./ALPHA27 == pytest.approx(.4)
    reste, sens = fuite27(moi, [chose(132., 260.)])
    assert sens[0] == -1 and reste > 0.                                            # away from what comes from the right


def _etat_bouclier(moi, choses):
    return {"choses": [[moi[0], moi[1], 20, 20, 50, 240, 240, 232, moi[2], moi[3], 0],
                       *([c[0], c[1], 20, 20, 50, *c[4], c[2], c[3], 0] for c in choses)], "moi": 0, "t": 0.}


def test_bouclier_muet_sans_preuve_puis_veto_vers_la_fuite():
    rouge, vert = (220, 50, 60), (70, 210, 120)
    suivi = SimpleNamespace(historique=[])
    b = Bouclier27()
    ops = lire21("hold ArrowRight+Space 400")
    proche = _etat_bouclier((500, 500, 0, 0), [(524, 500, -200, 0, rouge)])
    suivi.historique.append((9.8, proche))
    assert b.filtrer(ops, suivi, 10.) is ops                 # nothing has killed yet: the shield says nothing
    b.rupture(suivi, 10.)                                    # the screen breaks with the red thing on the player
    assert b.candidat is not None and not b.confirmer(100.)  # (too late to be about that break)
    b.rupture(suivi, 10.)
    assert b.confirmer(14.) and b.dangers and b.compte["dangers_appris"] == 1    # the coach read a failure
    suivi.historique.append((20., _etat_bouclier((500, 500, 0, 0), [(600, 500, -300, 0, rouge)])))
    garde = b.filtrer(ops, suivi, 20.)
    assert garde is not ops and b.compte["vetos"] == 1
    assert "ArrowRight" not in garde[0].touches and "ArrowLeft" in garde[0].touches and "Space" in garde[0].touches
    assert b.filtrer(lire21("hold ArrowLeft 400"), suivi, 20.)[0].touches == ("ArrowLeft",)    # already the escape
    suivi.historique.append((21., _etat_bouclier((500, 500, 0, 0), [(600, 500, -300, 0, vert)])))
    assert b.filtrer(ops, suivi, 21.) is ops                 # a colour that never killed is no danger
    suivi.historique.append((22., _etat_bouclier((500, 500, 0, 0), [(900, 500, -300, 0, rouge)])))
    assert b.filtrer(ops, suivi, 22.) is ops                 # more than 0.4 s away: no veto
    sans_moi = dict(_etat_bouclier((500, 500, 0, 0), [(600, 500, -300, 0, rouge)]), moi=None)
    suivi.historique.append((23., sans_moi))
    assert b.filtrer(ops, suivi, 23.) is ops                 # the player is not known: no veto
    lettres = b.filtrer(lire21("hold d+Mouse 600 300"), SimpleNamespace(historique=[(
        24., _etat_bouclier((500, 500, 0, 0), [(600, 500, -300, 0, rouge)]))]), 24.)
    assert "a" in lettres[0].touches and "d" not in lettres[0].touches       # the same family of keys, the other way
    assert lettres[0].boutons == ("left",) and lettres[0].xy == (600, 300)   # fire and pointer are kept


def test_rejeu_hors_ligne_compte_les_morts_prises_et_les_fausses_alarmes():
    moi = (500., 500., 0., 0., 20., 20.)
    vient = lambda k: (moi, [(500.+60.*k+32., 500., -300., 0., 20., 20.)])      # 60 units nearer each decision,
    fenetre = [vient(k) for k in range(8, -1, -1)]                               # in contact on the last state
    inconnue = [None]*8
    loin = [(moi, [(900., 500., -50., 0., 20., 20.)])]*20
    bilan = rejouer27([fenetre, inconnue], loin)
    assert bilan["morts"] == 2 and bilan["morts_prises"] == 1 and bilan["morts_sans_joueur"] == 1
    assert bilan["part_prises"] == .5 and bilan["calmes"] == 20 and bilan["faux"] == 0 and bilan["part_faux"] == 0.
    assert bilan["alarmes_au_dela_de_0_4_s"] == 0
    assert rejouer27([], [])["part_prises"] is None


# ---- the assembled agent ----

def test_source_assemblee_des_bras_27_sans_doublon_ni_import_du_projet():
    import ast
    from collections import Counter
    from notebooks.generer_phase27 import BRAS27, FINAL27, MOTEUR_A27, NATIF27, code_bras27

    sources = {bras: code_bras27(bras) for bras in (*BRAS27, "27-final")}
    assert sources["27-final"] == sources[FINAL27] != sources["27-clean"]       # the arm the duel kept ...
    assert FINAL27 == "27-full" and BRAS27[FINAL27][1] is False                 # ... and the shield stays off
    assert "pilotes=True, bouclier=False" in sources["27-full"] and "pilotes=False, bouclier=False" in sources["27-clean"]
    assert "pilotes=True, bouclier=True" in sources["27-bouclier"]         # the shield plays in no compared arm
    assert repr(NATIF27) in sources["27-natif"] and NATIF27["presence_penalty"] == 1.5 and NATIF27["temperature"] == .7
    for source in sources.values():
        arbre = ast.parse(source)
        assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith(("agent", "notebooks", "evaluation"))
                       for n in ast.walk(arbre))
        noms = Counter(n.name for n in arbre.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
        assert {k for k, v in noms.items() if v > 1} <= {"Agent"}
        assert source.count("class AgentPhase27(AgentPhase21)") == 1 and "class Agent(AgentPhase27)" in source
    assert MOTEUR_A27["remplacer"]["--context-length"] == ["65536"] and "--enable-strict-thinking" in MOTEUR_A27["retirer"]
    assert MOTEUR_A27["ajouter"][-2:] == ["--default-chat-template-kwargs", '{"preserve_thinking":true}']


def test_fichiers_des_phases_precedentes_non_touches_par_la_phase_27():
    import subprocess
    from pathlib import Path
    racine = Path(__file__).resolve().parents[1]
    figes = ["agent/phase10.py", "agent/phase11.py", "agent/phase14b.py", "evaluation/score_public_phase13.py",
             "evaluation/phase14_banc.py", *(f"agent/phase{n}.py" for n in (21, 22, 23, 24, 25, 26)), "agent/phase26b.py",
             "agent/grille26.py", "agent/repl26.py", "agent/vision26.py", "agent/controle26.py", "agent/hud_ocr26.py",
             "agent/final23.py", "agent/final24.py", "agent/perception25.py", "agent/memoire25.py"]
    try:
        sortie = subprocess.run(["git", "diff", "--name-only", "fd8f7f7", "--", *figes], cwd=racine, capture_output=True,
                                text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available here")
    if sortie.returncode:
        pytest.skip("the reference revision is not in this checkout")
    assert sortie.stdout.split() == []


# ---- the careful tile world ----

SALLE_CAISSE = [["########", "#......#", "#..$...#", "#......#", "#..@.*.#", "########"]]


def test_la_poussee_de_reconnaissance_ne_colle_pas_la_caisse_au_mur():
    from agent.grille26 import Monde26b
    from agent.phase27 import Monde27
    from tests.test_phase26b import piloter

    ancien = MondeTuiles(SALLE_CAISSE, tuile=24, marge=(16, 40))
    piloter(ancien, Monde26b(), limite=120)
    assert ancien.salles[0][1][3] == "$" and not ancien.gagne      # Phase 26B: pushed up against the wall, lost
    env = MondeTuiles(SALLE_CAISSE, tuile=24, marge=(16, 40))
    monde = Monde27()
    piloter(env, monde, limite=120)
    assert monde.compte["pousses_evitees"] >= 1                   # the push from below was refused
    assert env.gagne and env.sous.get((0, 4, 5)) == "*" and env.salles[0][4][5] == "$"    # the box is on its goal
    assert env.salles[0][1][3] == "."                             # and never went against the top wall


def test_poussee_risquee_prise_quand_rien_d_autre_ne_vaut_un_pas():
    from agent.phase27 import Monde27
    from tests.test_phase26b import piloter

    env = MondeTuiles([["#####", "#...#", "#.$.#", "#@..#", "#####"]], tuile=24, marge=(16, 40))    # a wall behind it
    monde = Monde27()                                                                               # from every side
    _, journal = piloter(env, monde, limite=80)
    assert monde.compte["pousses_risquees"] >= 1 and any(genre == "pousse" for _, genre in journal)
    assert env.salles[0][2][2] != "$"                         # a preference, never a ban: the thing was tested
    assert monde._pousse_risquee([]) is None and monde._pousse_risquee(None) is None


# ---- the bench on real web games ----

def test_normalisation_des_jeux_de_jam_et_plans_des_campagnes_27():
    from evaluation.bench_hf_rtx6000 import CAMPAIGNS27, JAM_S27, MICRO27, plan
    from evaluation.openjam27 import ECHANTILLON27, normaliser

    assert normaliser(5., {"reference": 5., "idle": 1.}) == (1., 1.)
    assert normaliser(3., {"reference": 5., "idle": 1.}) == (.5, .5)
    assert normaliser(21., {"reference": 5., "idle": 1.}) == (1., 5.)          # clipped, the ratio kept beside
    assert normaliser(0., {"reference": 5., "idle": 1.}) == (0., -.25)
    assert normaliser(None, {"reference": 5., "idle": 1.}) == (None, None)
    assert normaliser(4., None) == (None, None) and normaliser(4., {"reference": 1., "idle": 1.}) == (None, None)
    assert len(ECHANTILLON27) == len(set(ECHANTILLON27)) == 15
    jeux = {jeu: {} for jeu in ECHANTILLON27}
    duel = plan({"campaign": "27-jam", "arms": {"26b-final": "", "27-clean": "", "27-full": ""}, "games": jeux}, False)
    assert len(duel) == 45 and all(d == JAM_S27 == 180 for *_, d in duel)
    assert {(b, j) for b, j, _, _ in duel} == {(b, j) for b in ("26b-final", "27-clean", "27-full") for j in jeux}
    premiers = [duel[3*n][0] for n in range(15)]             # the arm that plays a game first turns from game to game
    assert premiers[:4] == ["26b-final", "27-clean", "27-full", "26b-final"]
    micro = plan({"campaign": "27-micro", "arms": {b: "" for b, _ in MICRO27}, "games": jeux}, False)
    assert [(b, d) for b, _, _, d in micro] == [("27-clean", 120)]*2+[("27-natif", 120)]*2+[("27-bouclier", 120)]
    banc = {j: {} for j in ("esquive20", "donjon20", "caisses20", "menus20", "tir20", "inverse20", "plateforme22",
                            "salles22", "atelier22")}
    coeur = plan({"campaign": "27-mcore", "arms": {"27-final": ""}, "games": banc}, False)
    assert len(coeur) == 36 and {g for _, _, g, _ in coeur} == {40507, 40508, 40509, 40510}
    with pytest.raises(ValueError):
        plan({"campaign": "27-public", "arms": {"27-final": ""}, "games": banc}, False)
    assert CAMPAIGNS27 == ("27-micro", "27-jam", "27-mcore", "27-public")


def test_controleur_lit_le_journal_de_la_partie():
    bac = Bac27()
    try:
        source = valider27("def control(s):\n    fins = [f for f in s.log if f[1] == 'E']\n"
                           "    return 'hold ArrowLeft 200' if fins else 'hold ArrowRight 200'")
        assert bac.echanger({"code": source}, delai=5.)[0]
        etat = {"choses": [], "moi": None, "t": 0., "journal": []}
        assert bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)[1]["cmd"] == "hold ArrowRight 200"
        etat["journal"] = [[12.4, "S", "30", 30.], [20., "E", "game over", None]]
        assert bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)[1]["cmd"] == "hold ArrowLeft 200"
    finally:
        bac.fermer()
