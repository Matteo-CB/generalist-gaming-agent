"""Phase 29, stage 1: the agent - 27-final without its bricks, then the grid bricks one by one."""
import io
import re

import pytest
from collections import Counter
from urllib.error import HTTPError

from agent.phase21 import ecrire21
from agent.phase27 import ACTEUR27, AgentPhase27, Client27, lire27
from agent.phase29 import (COTE_ACTEUR29, EFFORT29, GRAMMAIRE29, PRIORITE_ACTEUR29, PRIORITE_COACH29, AgentPhase29)
from tests.test_phase27 import COACH_JOUE, CONTROLE_FUITE, attendre_coach, serveur27
from tests.test_phase28 import Arene28, images, jouer28, tourner


def agent29(**options):
    ouvrir = serveur27(**{k: options.pop(k) for k in ("acteur", "coach", "pensee") if k in options})
    agent = AgentPhase29(Client27(ouvrir=ouvrir), **options)
    agent.avec_grille = False
    return agent, ouvrir.faux


def _duel29(ticks, coach, acteur, **arene):
    """27-final and the agent of this phase with none of its bricks, on two copies of the same game with the
    same replies of the engine; the coach's reply is waited for before every decision."""
    joueurs = []
    for classe in (AgentPhase27, AgentPhase29):
        ouvrir = serveur27(coach=coach(), acteur=acteur())
        agent = classe(Client27(ouvrir=ouvrir), pilotes=True)
        agent.avec_grille = False
        joueurs.append((agent, ouvrir.faux, Arene28(**arene), []))
    try:
        for k in range(ticks):
            for agent, faux, env, actions in joueurs:
                attendre_coach(agent)
                retour = actions[-1][1] if actions else None
                action = agent.step(env.obs(round(.2*k, 2), retour), [])
                actions.append(((action.tool, action.params, action.meta.get("phase21")), env.appliquer(action)))
        for agent, *_ in joueurs:
            attendre_coach(agent)
        return joueurs
    except BaseException:
        for agent, *_ in joueurs:
            agent.fermer()
        raise


def test_sans_brique_l_agent_29_est_27_final_requete_pour_requete():
    def coach():
        compte = [0]

        def repondre(corps):
            compte[0] += 1
            if compte[0] == 2:                               # a controller that plays
                return COACH_JOUE+"\nCODE:\n```python\n"+CONTROLE_FUITE+"```\n"
            if compte[0] == 4:                               # one that is refused before it runs
                return COACH_JOUE+"\nCODE:\n```python\nimport os\ndef control(s):\n    return 'tap Space'\n```\n"
            if compte[0] in (6, 7):                          # two moves of a turn game
                return COACH_JOUE.replace("MODE: live", "MODE: turns").replace("ACT: hold ArrowRight 400", "ACT: click 500 500")+"\nCODE: none"
            if compte[0] == 9:
                return COACH_JOUE.replace("STATE: playing", "STATE: over")+"\nREFLECT: hit by a red square, stay left\nCODE: none"
            return COACH_JOUE+"\nCODE: keep"
        return repondre

    joueurs = _duel29(420, coach, lambda: tourner(["hold ArrowRight 300", "The square is safe.", "tap Space", "hold ArrowLeft 500"]),
                      rouges=((150, 0), (60, -80)), chute=4.)
    try:
        (a27, f27, e27, x27), (a29, f29, e29, x29) = joueurs
        assert [x[0] for x in x27] == [x[0] for x in x29]                    # the same action at every decision
        assert f27.roles == f29.roles and f27.corps == f29.corps             # the same requests: texts, pictures, efforts
        efforts = Counter(c["chat_template_kwargs"].get("reasoning_effort") for c, r in zip(f29.corps, f29.roles) if r == "coach")
        assert efforts["xhigh"] >= 1 and efforts["medium"] >= 3              # (the efforts of Phase 27, as they were)
        assert {k: a29.statistiques[k] for k in a27.statistiques} == dict(a27.statistiques)
        assert a29.statistiques["pilotes_lances27"] >= 1 and a29.statistiques["vides21"] >= 5
        assert all(a29.statistiques[k] == 0 for k in a29.statistiques if k.endswith("29"))
        assert e27.fins == e29.fins and (e27.x, e27.y) == (e29.x, e29.y)
    finally:
        for agent, *_ in joueurs:
            agent.fermer()


def test_grammaire_29_le_langage_de_commandes_et_rien_d_autre():
    motif = re.compile(GRAMMAIRE29)
    for programme in ("click 500 620", "rclick 12 7", "clicks 480 520 15; click 850 200", "move 300 400 250", "drag 700 500 300 500",
                      "scroll 500 500 -300", "tap ArrowLeft 2; tap ArrowDown 2", "hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight",
                      "hold w+Mouse 610 340 600; hold d+Mouse 650 330", "hold RMB 10 990 80", "wait 0", "tap r",
                      "; ".join(["tap ArrowUp"]*8)):
        assert motif.fullmatch(programme), programme
        ops = lire27(programme)
        assert ops and ecrire21(ops) == programme                             # the reader takes it whole, as written
    for texte in ("The square is safe.", "<tool_call>", ";", "R", "type hello", "click 500", "click 1000 20", "click #3",
                  "tap Space;tap Space", "Click 500 620", "; ".join(["tap ArrowUp"]*9), ""):
        assert not motif.fullmatch(texte), texte
    assert "{" not in GRAMMAIRE29 and "*" not in GRAMMAIRE29 and "\\d" not in GRAMMAIRE29


def test_requete_du_joueur_une_image_texte_stable_avec_les_consignes_sous_grammaire():
    def corps_acteur(**options):
        agent, faux = agent29(acteur="hold ArrowRight 300", pilotes=False, **options)
        try:
            env = Arene28()
            _, retour = jouer28(agent, env, 3)
            attendre_coach(agent)
            agent.notes = "SCREEN: a field\nPLAN: go right"
            jouer28(agent, env, 12, t0=.6, retour=retour)
            return [c for c, r in zip(faux.corps, faux.roles) if r == "actor"], agent
        finally:
            agent.fermer()
    avant, _ = corps_acteur()
    apres, agent = corps_acteur(requete=True, grammaire=True)
    assert len(avant) == len(apres) >= 3                                       # the same game, reply for reply
    for a, b in zip(avant[-2:], apres[-2:]):
        ancien, nouveau = a["messages"][-1]["content"], b["messages"][-1]["content"]
        assert [p["type"] for p in ancien] == ["image_url", "image_url", "text"]
        assert [p["type"] for p in nouveau] == ["image_url", "text"]          # one picture, of NOW
        assert max(images(b)[0]) <= COTE_ACTEUR29 and max(images(b)[0]) <= max(images(a)[-1])       # at the player's size
        systeme, queue = b["messages"][0]["content"], nouveau[-1]["text"]
        assert systeme.startswith(ACTEUR27+"\n\nTHIS GAME:\nBrief: ") and "NOTES from your coach:" in systeme
        assert queue.startswith("Game time: ") and queue.endswith("The screenshot is NOW. Your commands:")
        stable = systeme.split("\n\nTHIS GAME:\n", 1)[1]
        perdu = set(ancien[-1]["text"].splitlines())-set((stable+"\n"+queue).splitlines())
        assert perdu == {"The first, smaller screenshot is the screen at your previous reply; the last is NOW. Your commands:"}
        assert b["regex"] == GRAMMAIRE29 and b["stop"] == ["\n"] and "priority" not in b
        assert {k: v for k, v in b.items() if k not in ("messages", "regex")} == {k: v for k, v in a.items() if k != "messages"}
    assert apres[-1]["messages"][0] == apres[-2]["messages"][0]               # the same head from one reply to the next
    assert agent.statistiques["requetes29"] == agent.statistiques["reponses_grammaire29"] == len(apres)
    seule, agent = corps_acteur(grammaire=True)                                # the grammar alone: the request of Phase 27
    assert [{k: v for k, v in c.items() if k != "regex"} for c in seule] == avant and all(c["regex"] == GRAMMAIRE29 for c in seule)
    assert agent.statistiques["requetes29"] == 0


def test_grammaire_et_priorite_lachees_quand_le_moteur_les_refuse():
    def refuse(champ):
        def acteur(corps):
            if champ in corps:
                raise HTTPError("http://x", 400, champ+" is not supported", {}, io.BytesIO(b""))
            return "hold ArrowLeft 300"
        return acteur
    for champ, options in (("regex", {"grammaire": True}), ("priority", {"priorite": True, "requete": True})):
        agent, faux = agent29(acteur=refuse(champ), pilotes=False, **options)
        try:
            actions, _ = jouer28(agent, Arene28(), 12)
            acteur = [c for c, r in zip(faux.corps, faux.roles) if r == "actor"]
            assert champ in acteur[0] and all(champ not in c for c in acteur[1:])        # asked once, then never again
            assert agent.statistiques["contraintes_lachees29"] == 1 and agent.statistiques["erreurs_inference"] == 0
            assert not (agent.grammaire_active if champ == "regex" else agent.priorite_active)
            assert any(str(a.meta.get("phase21", "")).startswith("acteur: hold ArrowLeft") for a in actions)     # no decision lost
        finally:
            agent.fermer()


def test_priorite_du_joueur_au_dessus_de_celle_du_coach_et_effort_constant():
    agent, faux = agent29(acteur="hold ArrowRight 300", pilotes=True, priorite=True, effort_constant=True, requete=True,
                          grammaire=True, coach=COACH_JOUE+"\nCODE: none")
    try:
        env = Arene28()
        _, retour = jouer28(agent, env, 3)
        attendre_coach(agent)
        jouer28(agent, env, 3, t0=.6, retour=retour)
        info = env.obs(40.).info
        agent.pilotage.note = "dropped: timeout"                              # Phase 27 asked xhigh here ...
        assert agent.pilotage.veut_code()
        attendre_coach(agent)
        AgentPhase27._demander_coach(agent, info, 40., "", "cle", False)
        attendre_coach(agent)
        agent.tour = True                                                     # ... and low there ...
        AgentPhase27._demander_coach(agent, info, 50., "", "cle", False)
        attendre_coach(agent)
        agent.tour = False
        AgentPhase27._demander_coach(agent, info, 60., "", "cle", True)       # ... and xhigh for an audit
        attendre_coach(agent)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        assert len(coachs) >= 4 and {c["chat_template_kwargs"]["reasoning_effort"] for c in coachs} == {EFFORT29}
        assert len({c["max_tokens"] for c in coachs}) == 1                    # one effort, one room for the thinking
        assert agent.statistiques["efforts_tenus29"] == 3
        assert all(c["priority"] == PRIORITE_COACH29 for c in coachs)
        assert all(c["priority"] == PRIORITE_ACTEUR29 for c, r in zip(faux.corps, faux.roles) if r == "actor")
        assert PRIORITE_ACTEUR29-PRIORITE_COACH29 >= 10                       # (the engine's threshold to preempt)
    finally:
        agent.fermer()
    # the one effort is a setting: asked at the largest, every request of the game is
    agent, faux = agent29(acteur="hold ArrowRight 300", pilotes=True, effort_constant=True, effort="xhigh",
                          coach=COACH_JOUE+"\nCODE: none")
    try:
        env = Arene28()
        _, retour = jouer28(agent, env, 3)
        attendre_coach(agent)
        agent.tour = True                                                     # (Phase 27 asked low here)
        AgentPhase27._demander_coach(agent, env.obs(40.).info, 40., "", "cle", False)
        attendre_coach(agent)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        assert len(coachs) >= 2 and {c["chat_template_kwargs"]["reasoning_effort"] for c in coachs} == {"xhigh"}
        assert len({c["max_tokens"] for c in coachs}) == 1 and coachs[0]["max_tokens"] > 6000
    finally:
        agent.fermer()
    with pytest.raises(ValueError):
        AgentPhase29(Client27(ouvrir=serveur27()), effort="tres haut")


def test_coach_lance_au_retour_du_joueur():
    def ordre(**options):
        agent, faux = agent29(acteur="hold ArrowRight 300", pilotes=False, **options)
        try:
            env = Arene28()
            jouer28(agent, env, 8)
            attendre_coach(agent)
            return faux.roles[:4], agent.statistiques
        finally:
            agent.fermer()
    avant, _ = ordre()
    apres, stats = ordre(coach_apres=True)
    assert "coach" in avant and "actor" in avant and avant.index("coach") < avant.index("actor")       # Phase 27: the coach first
    assert apres.index("actor") < apres.index("coach") and stats["coachs_apres29"] >= 1                # here: the player first


def test_ecran_de_la_reponse_precedente_rendu_au_joueur_en_petit():
    from agent.phase29 import COTE_AVANT29

    def corps_acteur(**options):
        agent, faux = agent29(acteur="hold ArrowRight 300", pilotes=False, requete=True, grammaire=True, **options)
        try:
            jouer28(agent, Arene28(), 14)
            return [c for c, r in zip(faux.corps, faux.roles) if r == "actor"]
        finally:
            agent.fermer()
    sans, avec = corps_acteur(), corps_acteur(avant=True)
    assert len(sans) == len(avec) >= 3
    premier, suivants = avec[0]["messages"][-1]["content"], [c["messages"][-1]["content"] for c in avec[1:]]
    assert [p["type"] for p in premier] == ["image_url", "text"]                # nothing to show before the first reply
    for avant, apres, reference in zip(suivants, avec[1:], sans[1:]):
        assert [p["type"] for p in avant] == ["image_url", "image_url", "text"]
        petite, grande = images(apres)
        assert max(petite) <= COTE_AVANT29 < max(grande) <= COTE_ACTEUR29 and images(reference) == [grande]
        assert avant[-1]["text"].endswith("the screen at your previous reply; the last is NOW. Your commands:")
        assert apres["messages"][0] == reference["messages"][0]                 # the same head as without it
