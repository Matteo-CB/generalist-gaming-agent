"""Phase 29, stage 2: the start step played once, and what the player is told of a still screen.

The small games below are drawn by this file; none borrows a colour, a size or a rule from the bench, from the
public games or from any game of a test set.
"""
from types import SimpleNamespace

import numpy as np

from agent.phase21 import BALAYAGE21, candidats21
from agent.phase27 import AgentPhase27, Client27
from agent.phase29 import CALME29, CENTRE29, AgentPhase29
from tests.test_phase26b import jpeg
from tests.test_phase27 import attendre_coach, serveur27
from tests.test_phase28 import Panneau28, textes, tourner

SANS_ETAT = "SCREEN: a panel\nSCORE: ?\nLEARNED: nothing yet\nPLAN: look\nMODE: live\nACT: move 400 900\nREFLECT: none"
MENU = "STATE: menu\n"+SANS_ETAT
JOUE = "STATE: playing\n"+SANS_ETAT


def touches29(action):
    """(keys, clicks) of an action of the loop."""
    if action.tool == "sequence":
        pas = action.params["steps"]
        return ({k for s in pas for k in s.get("keys", ())},
                [(s["x"], s["y"]) for s in pas if s.get("buttons") and "x" in s])
    if action.tool == "press_key":
        return {action.params["key"]}, []
    if action.tool == "hold_keys":
        return set(action.params["keys"]), []
    if action.tool == "click":
        return set(), [(action.params["x"], action.params["y"])]
    return set(), []


class Boutique29(Panneau28):
    """The panel of buttons with a shop: a click on its third button opens a panel over everything, and any
    click closes it. The game never has a title screen: its opening is the game itself."""

    def __init__(self):
        super().__init__()
        self.ouverte, self.bascules = False, 0

    def image(self):
        if not self.ouverte:
            return super().image()
        img = np.empty((250, 400, 3), np.uint8)
        img[:] = (214, 210, 200)
        img[30:60, 40:360] = (40, 40, 60)
        img[100:130, 150:250] = (30, 120, 60)
        return img

    def appliquer(self, action):
        for x, y in touches29(action)[1]:
            self.clics.append((x, y))
            if self.ouverte:
                self.ouverte, self.bascules = False, self.bascules+1
                continue
            for k, (x0, y0, x1, y1) in enumerate(self.BOUTONS):
                if x0 <= x < x1 and y0 <= y < y1:
                    if k == 2:
                        self.ouverte = True
                    else:
                        self.lampes[k] ^= 1
        return {"ok": True}


class Titre29:
    """320x200. A title screen that Space leaves (with `bouton`: a click on its button, and nothing else); then
    a square the arrows move under a bar that crosses the screen. `finir()` ends the run: the title again."""
    BOUTON = (120, 58, 200, 70)

    def __init__(self, controles="Press Space to start. Arrow keys move.", bouton=False):
        self.controles, self.bouton = controles, bouton
        self.titre, self.x, self.n, self.departs = True, 160., 0, []

    def finir(self):
        self.titre = True

    def image(self):
        img = np.empty((200, 320, 3), np.uint8)
        if self.titre:
            img[:] = (200, 204, 214)
            img[110:140, 60:260] = (30, 40, 120)
            x0, y0, x1, y1 = self.BOUTON
            img[y0:y1, x0:x1] = (120, 30, 40)
            return img
        img[:] = (16, 18, 28)
        img[170:180, int(self.x):int(self.x)+10] = (240, 240, 232)
        img[20:60, (30*self.n) % 240:(30*self.n) % 240+80] = (220, 50, 60)
        return img

    def obs(self, t, retour=None):
        data = jpeg(self.image(), 95)
        return SimpleNamespace(image=data, elapsed_s=t, program_left_s=0., held={"keys": [], "buttons": []},
                               last_action=retour or {"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                               frame=int(round(t*20)),
                               info={"width": 320, "height": 200, "fps": 20, "grid_frames": 4, "remaining_s": max(0., 600.-t),
                                     "controls": self.controles, "description": "Stay under the red bar."})

    def appliquer(self, action):
        touches, clics = touches29(action)
        self.n += 1
        if self.titre:
            x0, y0, x1, y1 = self.BOUTON
            if any(x0 <= x < x1 and y0 <= y < y1 for x, y in clics) if self.bouton else "Space" in touches:
                self.titre = False
                self.departs.append(self.n)
        else:
            self.x = min(300., max(2., self.x+8*(("ArrowRight" in touches)-("ArrowLeft" in touches))))
        return {"ok": True}


def partie(classe, env, ticks, *, acteur, coach, evenements=None, **options):
    """`ticks` decisions of an agent on a game, the coach's reply waited for before each; `evenements`: what
    happens to the game before a given decision. The notes of the loop, decision by decision."""
    ouvrir = serveur27(acteur=acteur, coach=coach)
    agent = classe(Client27(ouvrir=ouvrir), pilotes=False, **options)
    agent.avec_grille = False
    notes, retour = [], None
    try:
        for k in range(ticks):
            if evenements and k in evenements:
                evenements[k](env)
            attendre_coach(agent)
            action = agent.step(env.obs(round(.2*k, 2), retour), [])
            notes.append((str(action.meta.get("phase21", "")), action.tool))
            retour = env.appliquer(action)
        attendre_coach(agent)
        return notes, agent, ouvrir.faux
    finally:
        agent.fermer()


def departs(notes, debut=0, fin=None):
    """Decisions the start step took (its inputs, and its waits) in a stretch of a game."""
    return [note for note, _ in notes[debut:fin] if note.startswith("depart")]


def test_un_jeu_immobile_n_est_pas_son_ecran_d_ouverture():
    # a lamp, the shop, out of the shop (the player's clicks are on the game area the loop framed, not on the frame)
    acteur = lambda: tourner(["click 240 125", "click 760 875", "click 500 500"])
    avant, a27, _ = partie(AgentPhase27, Boutique29(), 200, acteur=acteur(), coach=SANS_ETAT)
    env = Boutique29()
    apres, a29, _ = partie(AgentPhase29, env, 200, acteur=acteur(), coach=SANS_ETAT, ouverture=True)
    # Phase 27: ten seconds of start inputs at the opening, and again every time the shop closes over that layout
    assert len(departs(avant, 0, 50)) >= 45 and len(departs(avant, 60)) >= 40
    # here: one pass (Space, Enter, one click at the centre: the controls name no start), then the model, for good
    assert [n for n in departs(apres) if ":" in n] == ["depart: tap Space", "depart: tap Enter", "depart: "+CENTRE29]
    assert not departs(apres, 8) and apres[7][0].startswith("acteur: ")
    assert env.bascules >= 5 and a29.statistiques["departs29"] == 1
    assert a29.statistiques["departs_retenus29"] >= 20 and a29.a_marche is None        # the layout came back; it stayed out
    assert a29.statistiques["depart21"] <= 7 < a27.statistiques["depart21"]


def test_retour_a_l_ecran_titre_apres_une_fin_la_touche_qui_a_marche_rejoue_aussitot():
    for classe, options in ((AgentPhase27, {}), (AgentPhase29, {"ouverture": True})):
        env = Titre29()
        notes, agent, _ = partie(classe, env, 80, acteur="hold ArrowRight 300", coach=SANS_ETAT,
                                 evenements={40: Titre29.finir}, **options)
        assert len(env.departs) == 2 and env.departs[0] <= 3 and env.departs[1] <= 43      # left at once, both times
        assert agent.a_marche == "tap Space" and not departs(notes, 6, 40) and not departs(notes, 46)
    assert agent.statistiques["departs29"] == 2 and agent.menu29


def test_premier_passage_court_puis_le_menu_lu_par_le_coach_rearme_le_balayage():
    controles = "Use the mouse."
    assert len([c for c in candidats21(controles) if c.startswith("click")]) == len(BALAYAGE21)//3     # nothing named
    # the coach reads a menu: the first pass, then every start input, and the button is found
    env = Titre29(controles, bouton=True)
    notes, agent, _ = partie(AgentPhase29, env, 60, acteur="move 400 300", coach=MENU, ouverture=True)
    envois = [n for n in departs(notes) if ":" in n]
    assert envois[:3] == ["depart: tap Space", "depart: tap Enter", "depart: "+CENTRE29]
    assert "depart: click 500 320" in envois and env.departs and agent.statistiques["departs29"] == 2
    assert agent.a_marche == "click 500 320"
    # the coach reads a game that plays: one pass, and not one start input more
    env = Titre29(controles, bouton=True)
    notes, agent, _ = partie(AgentPhase29, env, 60, acteur="move 400 300", coach=JOUE, ouverture=True)
    assert len([n for n in departs(notes) if ":" in n]) <= 3 and not departs(notes, 8)
    assert agent.statistiques["departs29"] == 1 and not env.departs
    # a start the controls name with a click: the clicks down the middle belong to the first pass
    env = Titre29("Click to start. Arrow keys move.", bouton=True)
    notes, agent, _ = partie(AgentPhase29, env, 30, acteur="move 400 300", coach=SANS_ETAT, ouverture=True)
    assert env.departs and env.departs[0] <= 8 and agent.a_marche == "click 500 320"


def test_ecran_immobile_lu_comme_joue_le_joueur_n_est_plus_pousse_vers_les_boutons():
    def alertes(coach, **options):
        _, agent, faux = partie(AgentPhase29, Panneau28(), 110, acteur="move 400 900", coach=coach, **options)
        return [t for t in textes(faux, "actor") if "The screen has not changed for" in t], agent, faux
    calme = CALME29.split("{n}")[1]
    figes, agent, faux = alertes(JOUE, alerte=True)
    assert figes and all(calme in t and "click a visible button" not in t for t in figes)
    assert agent.statistiques["alertes_calmes29"] == len(figes)
    assert any("click a visible button" in t for t in textes(faux, "coach"))            # the coach is told as before
    figes, agent, _ = alertes(MENU, alerte=True)                                        # a menu: buttons are the way out
    assert figes and all("click a visible button" in t for t in figes) and not agent.statistiques["alertes_calmes29"]
    figes, agent, _ = alertes(JOUE)                                                     # without the brick: Phase 27
    assert figes and all("click a visible button" in t for t in figes)


def test_bras_assembles_en_un_seul_fichier_et_le_bras_de_l_etape_joue():
    import ast
    from collections import Counter

    import pytest

    from notebooks.generer_phase29 import BRAS29, DEPART29, GRILLE29, code29, code_bras29

    assert list(BRAS29) == ["29-socle", "29-grammaire", "29-grille", "29-depart"]
    assert DEPART29 == {**GRILLE29, "ouverture": True, "alerte": True}
    sources = {bras: code_bras29(bras) for bras in BRAS29}
    assert len(set(sources.values())) == len(BRAS29)
    assert sources["29-socle"].rstrip().endswith("super().__init__(client, pilotes=True)")
    assert sources["29-depart"].rstrip().endswith(
        "pilotes=True, alerte=True, coach_apres=True, effort_constant=True, grammaire=True, ouverture=True, requete=True)")
    for source in sources.values():
        arbre = ast.parse(source)
        assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith(("agent", "notebooks", "evaluation"))
                       for n in ast.walk(arbre))
        noms = Counter(n.name for n in arbre.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
        assert {k for k, v in noms.items() if v > 1} <= {"Agent"}
        assert source.count("class AgentPhase29(AgentPhase27)") == 1 and "class Agent(AgentPhase29)" in source
    with pytest.raises(ValueError):
        code29(inconnue=True)
    # the file of the stage's arm, as a notebook would run it: its own classes, on a game with a title screen
    espace = {"__name__": "agent29"}
    exec(compile(sources["29-depart"], "phase29-agent.py", "exec"), espace)
    ouvrir = serveur27(acteur="hold ArrowRight 300", coach=SANS_ETAT)
    agent = espace["Agent"](espace["Client27"](ouvrir=ouvrir))
    env, retour = Titre29(), None
    try:
        for k in range(30):
            if agent.coach.fil is not None:
                agent.coach.fil.join(5.)
            action = agent.step(env.obs(round(.2*k, 2), retour), [])
            retour = env.appliquer(action)
        assert env.departs and env.departs[0] <= 3 and env.x > 160.            # started with Space, then played
        assert agent.statistiques["departs29"] == 1 and agent.statistiques["reponses_grammaire29"] >= 5
        assert agent.statistiques["erreurs_inference"] == 0 and not agent.erreurs_vlm
        assert all("regex" in c for c, r in zip(ouvrir.faux.corps, ouvrir.faux.roles) if r == "actor")
    finally:
        agent.fermer()
