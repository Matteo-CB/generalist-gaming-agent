"""Phase 29, stage 2: the start step played once, what the player is told of a still screen, the way out of an
end screen played again, the controller that plays again after a scene break.

The small games below are drawn by this file; none borrows a colour, a size or a rule from the bench, from the
public games or from any game of a test set.
"""
from types import SimpleNamespace

import numpy as np

from agent.phase21 import BALAYAGE21, candidats21
from agent.phase27 import AgentPhase27, Client27
from agent.phase29 import CALME29, CENTRE29, AgentPhase29
from tests.test_phase26b import jpeg
from tests.test_phase27 import COACH_JOUE, CONTROLE_FUITE, attendre_coach, serveur27
from tests.test_phase28 import Arene28, Panneau28, textes, tourner

SANS_ETAT = "SCREEN: a panel\nSCORE: ?\nLEARNED: nothing yet\nPLAN: look\nMODE: live\nACT: move 400 900\nREFLECT: none"
MENU = "STATE: menu\n"+SANS_ETAT
JOUE = "STATE: playing\n"+SANS_ETAT
FINI = "STATE: over\n"+SANS_ETAT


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


class Fin29(Titre29):
    """The same game with no title screen: `finir()` shows an end panel that one key alone leaves (r, then
    whatever `touche` is set to)."""

    def __init__(self):
        super().__init__("Arrow keys move.")
        self.titre, self.fin, self.touche, self.sur_fin = False, False, "r", []

    def finir(self):
        self.fin = True
        self.sur_fin.append(0)

    def image(self):
        if not self.fin:
            return super().image()
        img = np.empty((200, 320, 3), np.uint8)
        img[:] = (206, 204, 214)
        img[40:70, 80:240] = (120, 30, 40)
        img[120:136, 100:220] = (40, 60, 150)
        return img

    def appliquer(self, action):
        if not self.fin:
            return super().appliquer(action)
        self.n += 1
        self.sur_fin[-1] += 1
        if self.touche in touches29(action)[0]:
            self.fin = False
        return {"ok": True}


def partie(classe, env, ticks, *, acteur, coach, evenements=None, pilotes=False, **options):
    """`ticks` decisions of an agent on a game, the coach's reply waited for before each; `evenements`: what
    happens to the game before a given decision. The notes of the loop, decision by decision."""
    ouvrir = serveur27(acteur=acteur, coach=coach)
    agent = classe(Client27(ouvrir=ouvrir), pilotes=pilotes, **options)
    agent.avec_grille = False
    notes, retour = [], None
    try:
        for k in range(ticks):
            if evenements and k in evenements:
                evenements[k](env)
            if getattr(agent, "fil_coach29", None) is not None:      # a coach request being written: let it start
                agent.fil_coach29.join()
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

    assert list(BRAS29) == ["29-socle", "29-grammaire", "29-grille", "29-depart", "29-vif", "29-zero", "29-preuve", "29-essais",
                            "29-candidat", "29-candidat-e", "29-candidat-x", "29-candidat-a", "29-rupture",
                            "29-rupture-vive"]
    assert BRAS29["29-rupture"] == {**BRAS29["29-candidat-e"], "code_libre": True, "tours_libres": True, "consigne_tours": True}
    assert BRAS29["29-rupture-vive"] == {**BRAS29["29-candidat-e"], "code_libre": True, "tours_libres": True, "tours_vifs": True}
    assert BRAS29["29-candidat-a"] == {**BRAS29["29-candidat-e"], "avant": True}
    assert BRAS29["29-candidat-x"] == {**BRAS29["29-candidat"], "effort": "xhigh"}
    assert "effort='xhigh', effort_constant=True" in code_bras29("29-candidat-x")
    assert BRAS29["29-candidat"] == {**BRAS29["29-zero"], "fond": True, "rapide": True}
    assert BRAS29["29-candidat-e"] == {**BRAS29["29-candidat"], "preuve": True, "essais": True}
    assert BRAS29["29-essais"] == {**BRAS29["29-preuve"], "essais": True}
    assert BRAS29["29-zero"] == {**GRILLE29, "ouverture": True, "leger": True, "plans": True}   # (what its duel kept)
    assert BRAS29["29-preuve"] == {**BRAS29["29-zero"], "preuve": True}
    assert DEPART29 == {**GRILLE29, "ouverture": True, "alerte": True} and BRAS29["29-vif"] == {**DEPART29, "reprise": True, "leger": True}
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
    assert "leger=True, ouverture=True, reprise=True, requete=True)" in sources["29-vif"]
    exec(compile(sources["29-candidat-e"], "phase29-agent.py", "exec"), espace)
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


def test_sortie_d_un_ecran_de_fin_retenue_puis_rejouee_avant_tout_modele():
    env = Fin29()
    essais = iter(["tap Space", "tap Enter", "tap r"]*4)
    changer = lambda e: (setattr(e, "touche", "Enter"), e.finir())
    notes, agent, faux = partie(AgentPhase29, env, 150, acteur=lambda corps: next(essais) if env.fin else "hold ArrowRight 300",
                                coach=lambda corps: FINI if env.fin else JOUE,
                                evenements={40: Fin29.finir, 70: Fin29.finir, 100: changer, 130: Fin29.finir},
                                ouverture=True, reprise=True)
    stats = agent.statistiques
    # the first end: the player finds the key at its third try, and the coach reads the panel as an end
    assert env.sur_fin[0] == 3 and stats["fins_apprises29"] == 1 and len(agent.fins29) == 1
    # the second: the key that left the panel plays at the first decision that shows it, before any model is asked
    assert env.sur_fin[1] == 1 and notes[70] == ("reprise: tap r", "press_key")
    # the third: that key leaves it no more; three tries, the player again, and the key that works is the one kept
    assert [n for n, _ in notes[100:106]] == ["reprise: tap r", "reprise", "reprise: tap r", "reprise", "reprise: tap r", "reprise"]
    assert notes[106][0].startswith("acteur: ") and not env.fin
    assert agent.fins29[0]["sortie"] == ("tap Enter", True) and stats["sorties_apprises29"] == 2
    # the fourth: the new one at once
    assert env.sur_fin[3] == 1 and notes[130][0] == "reprise: tap Enter" and stats["sorties_jouees29"] == 5
    assert stats["sorties_oubliees29"] == 0 and stats["depart21"] <= 7                 # (the start step: its one pass)
    # without the brick the player is asked on every end panel
    env = Fin29()
    essais = iter(["tap Space", "tap Enter", "tap r"]*4)
    notes, agent, _ = partie(AgentPhase29, env, 80, acteur=lambda corps: next(essais) if env.fin else "hold ArrowRight 300",
                             coach=lambda corps: FINI if env.fin else JOUE, evenements={40: Fin29.finir, 70: Fin29.finir},
                             ouverture=True)
    assert env.sur_fin == [3, 3] and not agent.fins29 and not any(n.startswith("reprise") for n, _ in notes)


def test_controleur_repris_sans_attendre_le_coach_quand_la_scene_a_change_de_nouveau():
    def coach():
        compte = [0]

        def repondre(corps):                                  # one controller, and never a word about it again
            compte[0] += 1
            return COACH_JOUE+("\nCODE:\n```python\n"+CONTROLE_FUITE+"```\n" if compte[0] == 2 else "")
        return repondre

    def tomber(env):                                          # the end panel of the arena: a second, then a new run
        env.panneau, env.fins = 20, env.fins+1
    pilotes = {}
    for reprise in (False, True):
        env = Arene28(rouges=((150, 0), (60, -80)), chute=4.)
        notes, agent, _ = partie(AgentPhase29, env, 230, acteur="hold ArrowRight 300", coach=coach(),
                                 evenements={140: tomber}, pilotes=True, reprise=reprise)
        pilotes[reprise] = [k for k, (n, _) in enumerate(notes) if n.startswith("pilote")]
        assert any("handed back: scene break" in e for e in agent.pilotage.evenements)
        assert agent.statistiques["reprises_pilote29"] == int(reprise)
    assert pilotes[False] and max(pilotes[False]) <= 141                               # Phase 27: it waits for the coach
    assert pilotes[True][:len(pilotes[False])] == pilotes[False]                       # the same game up to the break,
    assert 150 <= min(k for k in pilotes[True] if k > 141) <= 158                      # then the controller again, once
    assert len([k for k in pilotes[True] if k > 158]) >= 60                            # the scene has changed back


def test_mouvement_d_une_decision_mesure_sur_des_images_decodees_petites():
    import io
    from time import perf_counter

    from PIL import Image

    from agent.phase21 import FIGE21, reduit21
    from agent.phase29 import reduit_vite29

    rng = np.random.default_rng(7)
    fond = np.asarray(Image.fromarray(rng.integers(0, 255, (250, 400, 3)).astype(np.uint8)).resize((1600, 1000), Image.BICUBIC))
    bouge, fixe = fond.copy(), fond.copy()
    bouge[400:520, 700:820] = 255                             # a thing of 120 pixels appears
    fixe[400:402, 700:702] = 255                              # four pixels change
    a, b, c = (jpeg(x, 80) for x in (fond, bouge, fixe))
    plein = lambda x, y: float(np.abs(reduit21(Image.open(io.BytesIO(y)))-reduit21(Image.open(io.BytesIO(x)))).mean())
    vite = lambda x, y: float(np.abs(reduit_vite29(y)-reduit_vite29(x)).mean())
    assert reduit_vite29(a).shape == (54, 96) and vite(a, a) == 0.
    assert abs(vite(a, b)-plein(a, b)) <= .1*plein(a, b) and plein(a, b) > FIGE21 < vite(a, b)       # the same motion,
    assert vite(a, c) < FIGE21 > plein(a, c)                                                    # the same stillness
    debut = perf_counter()
    for _ in range(10):
        reduit21(Image.open(io.BytesIO(a)))
    entier = perf_counter()-debut
    debut = perf_counter()
    for _ in range(10):
        reduit_vite29(a)
    assert perf_counter()-debut < .75*entier                  # (a third of the time on an idle machine)
    env = Titre29()
    obs = env.obs(0.)
    for leger in (False, True):
        ouvrir = serveur27(acteur="hold ArrowRight 300", coach=SANS_ETAT)
        agent = AgentPhase29(Client27(ouvrir=ouvrir), pilotes=False, leger=leger)
        try:
            assert agent._mouvement(obs) == 0.
            obs2 = env.obs(.2)
            obs2.frames = [(0., a), (.05, a), (.1, b), (.15, b)]
            assert agent._mouvement(obs2) == (vite(a, b) if leger else plein(a, b))
        finally:
            agent.fermer()


def test_mode_tour_les_coups_du_coach_joues_un_a_un_sans_l_attendre():
    from agent.phase27 import COACH27
    from agent.phase29 import ACT_PLAN29, ACT_TOUR27, PLAN_MAX29

    tours = ("STATE: playing\nSCREEN: a panel of buttons\nSCORE: ?\nLEARNED: a click lights a lamp\nPLAN: light them\n"
             "MODE: turns\nACT: click 240 125; click 240 500; click 760 875; click 500 500; click 100 100\nREFLECT: none")

    def coups(**options):
        env = Panneau28()
        notes, agent, faux = partie(AgentPhase29, env, 90, acteur="move 400 900", coach=tours, **options)
        joues = [(k, n) for k, (n, _) in enumerate(notes) if n.startswith("tour: ") and n != "tour: wait"]
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        return joues, agent, coachs, env
    avant, a27, coachs27, env27 = coups()
    apres, agent, coachs, env = coups(plans=True)
    # Phase 27: the five commands of a reply go as one program, then the coach is waited for
    assert all(n.count(";") == 4 for _, n in avant) and a27.statistiques["coups_tour27"] == len(avant) <= len(coachs27)
    assert all(ACT_TOUR27 in str(c["messages"][0]["content"]) for c in coachs27)
    # here: one command at a time, four of a reply at most, each once the screen has settled; fewer replies asked
    assert all(";" not in n for _, n in apres) and len(apres) >= 2*PLAN_MAX29
    suite = [n for _, n in apres[:PLAN_MAX29+1]]
    assert suite == ["tour: click 240 125", "tour: click 240 500", "tour: click 760 875", "tour: click 500 500", "tour: click 240 125"]
    assert min(b-a for (a, _), (b, _) in zip(apres, apres[1:])) >= 6                       # (1.2 s and a still screen)
    assert agent.statistiques["plans29"] >= 2 and agent.statistiques["coups_plan29"] >= 6
    assert len(coachs) <= len(apres)//PLAN_MAX29+2 and all(ACT_PLAN29 in str(c["messages"][0]["content"]) for c in coachs)
    assert len({str(c["messages"][0]["content"]) for c in coachs}) == 1                   # one head for the whole game
    assert ACT_TOUR27 in COACH27 and ACT_PLAN29 not in COACH27
    assert len(env.clics) == len(apres) and len(env27.clics) == 5*len(avant)             # (every command reached the game)


def test_chaque_sejour_de_l_etape_de_depart_est_un_seul_passage():
    # a layout that no start input leaves, read as an end by the coach again and again (a one-key game whose
    # game screen is its opening screen): each reading opens a stay, and each stay is one press, not ten seconds
    env = Titre29("Press Space to start.", bouton=True)
    notes, agent, _ = partie(AgentPhase29, env, 300, acteur="move 400 300", coach=FINI, ouverture=True)
    sejours = agent.statistiques["departs29"]
    assert sejours >= 3 and not env.departs and agent.a_marche is None
    assert [n for n in departs(notes) if ":" in n] == ["depart: tap Space"]*sejours     # one candidate, once a stay
    assert agent.statistiques["depart21"] <= 3*sejours                                  # (ten seconds were fifty decisions)
    assert sum(not n.startswith("depart") for n, _ in notes) >= 300-3*sejours           # the rest is the game's


def test_requete_du_coach_ecrite_dans_son_fil_apres_le_retour_de_l_action(monkeypatch):
    import threading

    ecrites = []
    demander = AgentPhase27._demander_coach

    def espion(self, *arguments):
        ecrites.append(threading.current_thread() is threading.main_thread())
        return demander(self, *arguments)
    monkeypatch.setattr(AgentPhase27, "_demander_coach", espion)

    def jouer(**options):
        ecrites.clear()
        notes, agent, faux = partie(AgentPhase29, Arene28(rouges=((150, 0), (60, -80)), chute=4.), 260,
                                    acteur=tourner(["hold ArrowRight 300", "tap Space", "hold ArrowLeft 500"]),
                                    coach=COACH_JOUE+"\nCODE: none", pilotes=True, grammaire=True, requete=True,
                                    effort_constant=True, coach_apres=True, **options)
        return notes, faux.corps, faux.roles, dict(agent.statistiques), list(ecrites), agent
    avant, apres = jouer(), jouer(fond=True)
    assert avant[0] == apres[0] and avant[2] == apres[2] and avant[1] == apres[1]      # the same game, the same requests
    assert avant[3] == apres[3] and avant[3]["coachs_apres29"] >= 4
    assert all(avant[4]) and not any(apres[4]) and len(avant[4]) == len(apres[4])       # written in the decision; in its own thread
    assert apres[5].fil_coach29 is None and not apres[5].erreurs_vlm                    # (closed: nothing left running)


def test_image_du_joueur_reduite_en_deux_temps_meme_image_a_tres_peu_pres():
    from PIL import Image

    from agent.phase29 import COTE_ACTEUR29

    rng = np.random.default_rng(11)
    fond = np.asarray(Image.fromarray(rng.integers(0, 255, (125, 200, 3)).astype(np.uint8)).resize((1600, 1000), Image.BICUBIC))
    image = Image.fromarray(fond)
    vues = {}
    for rapide in (False, True):
        ouvrir = serveur27(acteur="hold ArrowRight 300", coach=SANS_ETAT)
        agent = AgentPhase29(Client27(ouvrir=ouvrir), pilotes=False, rapide=rapide)
        try:
            agent.cadre.voir(image, 1600, 1000)
            vues[rapide] = np.asarray(agent._vue29(image), np.int16)
        finally:
            agent.fermer()
    reference = image.copy()
    reference.thumbnail((COTE_ACTEUR29, COTE_ACTEUR29))
    assert vues[False].shape == vues[True].shape and max(vues[True].shape[:2]) == COTE_ACTEUR29
    assert vues[False].shape[:2] == reference.size[::-1]                               # (the size of Phase 29's picture)
    ecart = np.abs(vues[True]-vues[False])
    assert 0 < float(ecart.mean()) < 2. and float((ecart > 24).mean()) < .01           # the same picture, a hair apart


def test_mode_tour_pris_au_clavier_quand_chaque_entree_se_dose():
    from agent.phase27 import COACH27
    from agent.phase29 import TOUR27, TOUR_LIBRE29

    clavier = ("STATE: playing\nSCREEN: a bridge game\nSCORE: 0\nLEARNED: a hold grows the bridge\nPLAN: measure the hold\n"
               "MODE: turns\nACT: hold Space 700\nREFLECT: none")

    def jouer_tours(**options):
        env = Titre29()
        notes, agent, faux = partie(AgentPhase29, env, 120, acteur="hold ArrowRight 300", coach=clavier, ouverture=True, **options)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        return [n for n, _ in notes if n.startswith("tour: ") and n != "tour: wait"], agent, coachs
    avant, a27, coachs27 = jouer_tours()
    apres, agent, coachs = jouer_tours(tours_libres=True, consigne_tours=True)
    assert not avant and a27.statistiques["tours_refuses27"] >= 1                  # Phase 27: turns needs the mouse
    assert apres and set(apres) == {"tour: hold Space 700"} and agent.statistiques["tours_clavier29"] >= 1
    assert all(TOUR27 in str(c["messages"][0]["content"]) for c in coachs27)
    assert all(TOUR_LIBRE29 in str(c["messages"][0]["content"]) and TOUR27 not in str(c["messages"][0]["content"]) for c in coachs)
    assert TOUR27 in COACH27 and "change one thing at a time" in TOUR_LIBRE29



def test_mode_tour_quitte_quand_le_jeu_bouge_seul_et_coups_du_coach_sans_reflexion():
    from tests.test_phase28 import Arene28

    clavier = ("STATE: playing\nSCREEN: a field\nSCORE: 0\nLEARNED: a hold moves the square\nPLAN: measure the hold\n"
               "MODE: turns\nACT: hold ArrowRight 300\nREFLECT: none")

    def jouer_vif(env, **options):
        notes, agent, faux = partie(AgentPhase29, env, 200, acteur="hold ArrowLeft 300", coach=clavier, **options)
        coachs = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        return notes, agent, coachs
    vivant = lambda: Arene28(rouges=tuple((30*k, -25*k) for k in range(10)), chute=30.)     # things keep falling
    notes, agent, _ = jouer_vif(vivant(), tours_libres=True)
    assert agent.statistiques["tours27"] == 1 and sum(n.startswith("acteur") for n, _ in notes) <= 3      # turns held
    notes, agent, _ = jouer_vif(vivant(), tours_libres=True, tours_vifs=True)
    assert agent.statistiques["tours_quittes29"] >= 3                                  # left each time it is taken
    assert sum(n.startswith("acteur") for n, _ in notes) >= 50                         # the fast player plays the live game
    # a still game: turns held, and the coach's moves there are asked without thinking
    notes, agent, coachs = jouer_vif(Arene28(), tours_libres=True, tours_vifs=True)
    assert not agent.statistiques["tours_quittes29"] and agent.statistiques["coups_directs29"] >= 3
    sans = [c for c in coachs if not c["chat_template_kwargs"].get("enable_thinking", True)]
    assert len(sans) >= 3 and all(c["max_tokens"] < 1000 for c in sans)
