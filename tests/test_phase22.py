"""Tests of the Phase 22 agent: movement and the keys behind it, the memory of a game, menus remembered and
cleared, the loop against a small simulated world with a scripted model, the source the notebooks carry.
No GPU, no browser; the only network is a local socket."""
import ast
import hashlib
import io
import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("gga.protocol")
from gga.protocol import validate

import agent.memoire22 as m22
import agent.perception22 as v22
import agent.phase21 as p21
import agent.phase22 as p22
from evaluation.phase13_gpu import INSTRUMENTATION13
from evaluation.phase14_banc import INSTRUMENTATION14
from evaluation.phase19_gpu import INSTRUMENTATION19
from notebooks.generer_phase20 import MOTEUR_A20, empreinte20
from notebooks.generer_phase22 import MODULES22, MOTEUR_A22, VARIANTES22, code22, preparer_qualification22

L, H = 1280, 720
RACINE = Path(p22.__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("GGA_NOTEBOOK_SOURCE22", Path.home()/"Generalist-Gaming-Agent"/"travail-phase19"/"phase19-banc-v1"))
avec_source = pytest.mark.skipif(not (SOURCE/"kernel-metadata.json").is_file(), reason="notebook source absent")
JEUX = ("asteroid", "blarglike", "cavebots", "off_line", "off-line", "capitalist", "esquive20", "donjon20",
        "caisses20", "colonie20", "menus20", "tir20", "inverse20", "plateforme22", "salles22", "atelier22", "game_id")
COACH = "STATE: playing\nSCREEN: a field\nSCORE: {score}\nDIED: none\nLEARNED: moving right is safe\nPLAN: keep right"
TITRE = [((440, 150, 840, 230), (250, 220, 60)), ((540, 330, 740, 400), (60, 200, 90)),
         ((540, 440, 740, 510), (200, 60, 60))]


def jpeg(image):
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG", quality=92)
    return tampon.getvalue()


def ecran(fond, rectangles=()):
    image = Image.new("RGB", (L, H), fond)
    dessin = ImageDraw.Draw(image)
    for boite, couleur in rectangles:
        dessin.rectangle(boite, fill=couleur)
    return image


def obs(image, t, retour=None, controles="Arrow keys to move. Press Space to start.", brief="Reach the flag."):
    return SimpleNamespace(image=jpeg(image), elapsed_s=t, frames=[], last_action=retour if retour is not None else {},
                           info={"description": brief, "controls": controles, "width": L, "height": H,
                                 "remaining_s": 600-t})


class Modele:
    """A scripted model: the actor's line (or a function of the call's number), the coach's reply."""

    def __init__(self, acteur="hold ArrowRight 300", coach=COACH.format(score=10), coupe=False, panne=False):
        self.acteur, self.coach, self.coupe, self.panne, self.appels = acteur, coach, coupe, panne, []

    def demander22(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        self.appels.append({"role": "acteur" if ligne else "coach", "tailles": [i.size for i in images],
                            "texte": texte, "systeme": systeme, "jetons":jetons})
        if self.panne:
            raise TimeoutError("down")
        if not ligne:
            return self.coach, False
        n = sum(a["role"] == "acteur" for a in self.appels)-1
        return (self.acteur(n) if callable(self.acteur) else self.acteur), self.coupe

    def demander(self, *arguments, **options):
        return self.demander22(*arguments, **options)[0]


def agent22(modele=None, **options):
    agent = p22.AgentPhase22(modele or Modele(), **options)
    agent.coach.client = agent.client
    return agent


class Monde:
    """A field with a pawn the keys move, a thing that drifts on its own, a counter. An input starts acting on
    the frame after the next one, as through the harness, and its keys stay down as long as its program holds
    them. `menu` shows a title screen until Space is pressed."""

    PAS = {"ArrowRight": (40, 0), "ArrowLeft": (-40, 0), "ArrowUp": (0, -40), "ArrowDown": (0, 40)}

    def __init__(self, pas=None, menu=False, derive=True):
        self.x, self.y, self.derive_x, self.score, self.menu, self.derive = 600, 400, 100, 0, menu, derive
        self.file, self.courant, self.pas = [None], [], pas or self.PAS

    def image(self):
        if self.menu:
            return ecran((20, 20, 40), TITRE)
        rectangles = [((0, 640, L, H), (70, 50, 30)), ((self.x, self.y, self.x+48, self.y+48), (240, 240, 240)),
                      ((20, 20, 60+8*(self.score % 16), 40), (250, 230, 40))]
        if self.derive:
            rectangles.append(((self.derive_x, 120, self.derive_x+48, 168), (250, 60, 60)))
        return ecran((90, 140, 200), rectangles)

    @staticmethod
    def _tranches(action):
        """The keys down at the start of each 200 ms slice of an input."""
        if action.tool == "press_key":
            return [(action.params["key"],)]
        if action.tool == "hold_keys":
            return [tuple(action.params["keys"])]*max(1, action.params["duration_ms"]//200)
        if action.tool != "sequence":
            return [()]
        images = [tuple(pas.get("keys", ())) for pas in action.params["steps"] for _ in range(pas["duration_frames"])]
        return [images[i] for i in range(0, len(images), 4)] or [()]

    def jouer(self, action):
        self.file.append(action)
        arrive = self.file.pop(0)
        if arrive is not None and arrive.tool != "skip":
            self.courant = self._tranches(arrive)
        for touche in self.courant.pop(0) if self.courant else ():
            if self.menu:
                self.menu = touche != "Space"
                continue
            dx, dy = self.pas.get(touche, (0, 0))
            self.x, self.y = min(L-60, max(10, self.x+dx)), min(580, max(60, self.y+dy))
        if not self.menu:
            self.derive_x = (self.derive_x+30) % (L-60)


def derouler(agent, monde, pas, t0=0., pendant=None):
    actions = []
    for i in range(pas):
        t = t0+.2*i
        action = agent.step(obs(monde.image(), t), [])
        validate(action.tool, action.params, L, H)
        assert all(isinstance(k, str) for k in action.meta) and json.dumps(action.params)
        if agent.coach.fil is not None:
            agent.coach.fil.join()
        monde.jouer(action)
        if pendant:
            pendant(i, monde)
        actions.append(action)
    return actions


# ---- movement ----

def petit(rectangles, fond=(90, 140, 200)):
    return v22.analyse22(ecran(fond, rectangles))


def test_a_patch_gets_where_it_went_whether_it_slid_or_jumped():
    for avant, apres, attendu in (((300, 300), (340, 300), "right"), ((300, 300), (300, 220), "up"),
                                  ((300, 300), (700, 300), "right"), ((800, 500), (760, 540), "down-left")):
        mouvement = v22.Mouvement22()
        mouvement.voir(petit([((*avant, avant[0]+48, avant[1]+48), (240, 240, 240))]))
        scene = mouvement.voir(petit([((*apres, apres[0]+48, apres[1]+48), (240, 240, 240))]))
        mobiles = [t for t in scene.taches if t["genre"] == "mobile"]
        assert mobiles and scene.bouge and not scene.camera
        total = (sum(t["dx"] for t in mobiles), sum(t["dy"] for t in mobiles))
        assert v22.direction22(*total) == attendu, (avant, apres, total)
        assert abs(mobiles[0]["x"]-(apres[0]+24)/L) < .08 and abs(mobiles[0]["y"]-(apres[1]+24)/H) < .08


def test_a_counter_is_told_from_a_clock_and_a_moving_view_from_objects():
    mouvement = v22.Mouvement22()
    mouvement.voir(petit([((20, 20, 60, 40), (250, 230, 40))]))
    scene = mouvement.voir(petit([((20, 20, 76, 40), (250, 230, 40))]))
    assert scene.compteur and scene.bouge and [t["genre"] for t in scene.taches] == ["compteur"]
    horloge = v22.Mouvement22()
    genres = []
    for i in range(12):                              # the same small place changing at every frame: a clock
        scene = horloge.voir(petit([((1100, 20, 1130+10*(i % 2), 40), (255, 255, 255))]))
        genres.append([t["genre"] for t in scene.taches])
    assert genres[-1] == ["horloge"] and not scene.bouge and not scene.compteur
    vue = v22.Mouvement22()
    vue.voir(petit([], (10, 10, 10)))
    assert vue.voir(petit([], (200, 200, 200))).camera
    fixe = v22.Mouvement22()
    fixe.voir(petit([]))
    scene = fixe.voir(petit([]))
    assert not scene.bouge and not scene.taches and scene.delta == 0.


def test_a_small_pawn_moving_one_cell_is_seen_where_the_whole_frame_mean_is_blind():
    avant, apres = ecran((30, 30, 30), [((600, 300, 640, 340), (200, 200, 60))]), \
        ecran((30, 30, 30), [((640, 300, 680, 340), (200, 200, 60))])
    assert float(np.abs(p21.reduit21(apres)-p21.reduit21(avant)).mean()) < p21.FIGE21
    mouvement = v22.Mouvement22()
    mouvement.voir(v22.analyse22(avant))
    assert mouvement.voir(v22.analyse22(apres)).bouge


def suivre(monde_pas, touches_par_pas, n=24):
    """A pawn under the keys and a thing drifting right on its own, seen by the tracker."""
    mouvement, suivi = v22.Mouvement22(), v22.Suivi22()
    x, y, ex = 600, 400, 100
    for i in range(n):
        touches = touches_par_pas(i)
        for touche in touches:
            dx, dy = monde_pas.get(touche, (0, 0))
            x, y = x+dx, y+dy
        ex += 30
        scene = mouvement.voir(petit([((x, y, x+48, y+48), (240, 240, 240)), ((ex, 120, ex+48, 168), (250, 60, 60))]))
        suivi.voir(scene, touches, .2*i)
    return suivi, (x, y)


def test_the_avatar_is_the_track_that_follows_the_keys():
    cycle = (("ArrowRight",), ("ArrowRight",), (), ("ArrowLeft",), ("ArrowUp",), ())
    suivi, (x, y) = suivre(Monde.PAS, lambda i: cycle[i % len(cycle)])
    assert suivi.avatar is not None and abs(suivi.avatar["x"]-(x+24)/L) < .1 and abs(suivi.avatar["y"]-(y+24)/H) < .1
    controles = suivi.controles()
    assert "ArrowRight->right" in controles and "ArrowLeft->left" in controles and "ArrowUp->up" in controles
    assert suivi.mobiles(.2*23) and all(p is not suivi.avatar for p in suivi.mobiles(.2*23))


def test_a_thing_that_drifts_whatever_is_held_is_credited_to_no_key():
    mouvement, suivi = v22.Mouvement22(), v22.Suivi22()
    cycle = (("ArrowUp",), ("2",), ("ArrowDown",), ("w",), ("ArrowRight",), ("ArrowLeft",), ("Space",), ())
    for i in range(64):                               # a line that draws itself, bending now and then
        x, y = 100+14*i, 300+int(60*np.sin(i/5))
        scene = mouvement.voir(petit([((x, y, x+40, y+40), (240, 240, 240))]))
        suivi.voir(scene, cycle[i % len(cycle)], .2*i)
    assert suivi.avatar is None and suivi.controles() == ""


def test_inverted_controls_and_dead_keys_are_read_off_the_screen():
    inverse = {"ArrowRight": (-40, 0), "ArrowLeft": (40, 0)}
    cycle = (("ArrowRight",), ("ArrowRight",), (), ("ArrowLeft",), ("x",), ("x",))
    suivi, _ = suivre(inverse, lambda i: cycle[i % len(cycle)])
    controles = suivi.controles()
    assert controles == "ArrowRight->left, ArrowLeft->right"       # nothing is claimed of x while things drift by
    mouvement, seul = v22.Mouvement22(), v22.Suivi22()
    for i in range(6):                                # nothing on the screen answers the key
        seul.voir(mouvement.voir(petit([])), ("e",) if i else (), .2*i)
    assert seul.controles() == "e->nothing"


def test_a_thing_coming_at_the_avatar_gives_a_time_to_contact():
    suivi = v22.Suivi22()
    suivi.avatar = {"x": .5, "y": .5, "vx": 0., "vy": 0., "l": .04, "h": .06, "t": 1., "pas": {}}
    vers = {"x": .2, "y": .5, "vx": .3, "vy": 0., "l": .04, "h": .06, "t": 1., "pas": {}}
    suivi.pistes = [suivi.avatar, vers]
    assert suivi.contact(1.) == pytest.approx(1., abs=.05)
    vers.update(vx=-.3)
    assert suivi.contact(1.) is None
    vers.update(vx=.3, y=.9)
    assert suivi.contact(1.) is None


def test_marks_are_drawn_around_things_and_the_grid_keeps_the_picture():
    cycle = (("ArrowRight",), ("ArrowRight",), (), ("ArrowLeft",), ("ArrowUp",), ())
    suivi, _ = suivre(Monde.PAS, lambda i: cycle[i % len(cycle)], n=23)
    vue = ecran((90, 140, 200))
    marquee = v22.marquer22(vue, None, (L, H), suivi, v22.Scene22(taches=[]), .2*22)
    assert marquee.size == vue.size and marquee.tobytes() != vue.tobytes()
    assert v22.marquer22(vue, None, (L, H), v22.Suivi22(), v22.Scene22(taches=[]), 0.) is vue
    grille = v22.quadriller22(vue)
    assert grille.size == vue.size and grille.tobytes() != vue.tobytes()
    assert np.abs(np.asarray(grille, dtype=int)-np.asarray(vue, dtype=int)).mean() < 6


# ---- memory ----

def salle(n):
    murs = [((0, 0, L, 40), (40, 40, 40)), ((0, H-40, L, H), (40, 40, 40))]
    murs += [((200*k+60*n, 200, 200*k+60*n+90, 500), (160, 90+30*n, 40)) for k in range(1+n)]
    return m22.empreinte22(ecran((30+25*n, 60, 90), murs))


def test_the_map_names_screens_follows_inputs_between_them_and_says_what_is_left():
    carte = m22.Carte22()
    a = carte.voir(salle(0), 0.)
    assert carte.voir(salle(0), .2)["id"] == a["id"] and a["visites"] == 1
    carte.essayer("ArrowRight")
    b = carte.voir(salle(1), 1., "ArrowRight")
    assert b["id"] != a["id"] and a["vers"]["ArrowRight"][b["id"]] == 1
    carte.voir(salle(0), 2., "ArrowLeft")
    for _ in range(4):
        carte.essayer("ArrowUp")
    ligne = carte.exploration(3., ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"))
    assert f"ArrowRight->screen {b['id']}" in ligne and "ArrowUp x4" in ligne and "not tried here" in ligne
    assert "ArrowDown" in ligne.split("not tried here: ")[1] and "ArrowRight" not in ligne.split("not tried here: ")[1]
    pion = m22.empreinte22(ecran((30, 60, 90), [((0, 0, L, 40), (40, 40, 40)), ((0, H-40, L, H), (40, 40, 40)),
                                                ((260, 200, 350, 500), (160, 90, 40)), ((700, 300, 740, 340), (255,) * 3)]))
    assert m22.ressemblance22(pion, salle(0)) >= m22.MEME22         # a sprite that moved is the same screen
    defile = m22.Carte22()
    for i in range(20):
        defile.voir(m22.empreinte22(ecran((40*i % 250, (200-35*i) % 255, (30+47*i) % 255))), .5*i)
    assert defile.defile(10.) and defile.exploration(10.) == ""


def test_the_ledgers_keep_trend_gains_and_causes_and_the_briefing_stays_short():
    assert [m22.nombre22(s) for s in ("$1,250", "Level 2 - 340 pts", "12.5", "?", "1 250")] == [1250., 2., 12.5, None,
                                                                                               1250.]
    memoire = m22.Memoire22()
    ops = p21.lire21("clicks 480 520 15")
    memoire.exemple(m22.signature22(ops), ops)
    memoire.lecture(10., "100")
    memoire.lecture(25., "160", [m22.signature22(ops)])
    memoire.mort(30.)
    memoire.cause(30., "Hit by a red block. ")
    memoire.cause(55., "hit by a red block")
    memoire.lecture(70., "160")
    memoire.inutile(1, "tap e")
    memoire.apprendre("the red blocks kill")
    assert memoire.gains.most_common(1)[0][0] == "click middle-centre" and memoire.vies == [60.]
    assert memoire.mortels() == ["hit by a red block"] and memoire.stagnation(70.) == 45.
    memoire.carte.voir(salle(0), 0.)
    memoire.carte.voir(salle(1), 1., "ArrowRight")
    briefing = memoire.briefing(70., "playing", "ArrowRight->right", ("ArrowLeft",), "go right "*40, p21.ecrire21)
    assert len(briefing) <= m22.BRIEFING22 and briefing.startswith("STATE: playing (score 160")
    for attendu in ("CONTROLS_VERIFIED: ArrowRight->right", "PROVEN (raised the score): clicks 480 520 15",
                    "NEVER_DO: died from: hit by a red block", "PLAN: go right", "flat for 45 s"):
        assert attendu in briefing, attendu
    assert "red blocks kill" in memoire.resume(70., p21.ecrire21)
    assert m22.signature22(p21.lire21("hold ArrowRight+Space 300; click 900 100")) == "ArrowRight+Space & click top-right"


def test_a_counter_that_changed_is_not_called_a_gain_and_what_paid_is_not_said_to_fail():
    memoire = m22.Memoire22()
    memoire.carte.voir(salle(0), 0.)
    ici = memoire.carte.ici["id"]
    saut, clics = p21.lire21("tap x"), p21.lire21("clicks 480 520 15")
    memoire.compteur(5., saut, m22.signature22(saut))             # lives, a timer, the score: the frame cannot tell
    assert not memoire.gains and memoire.stagnation(9.) == 4.
    briefing = memoire.briefing(9., "playing", "", (), "", p21.ecrire21)
    assert "PROVEN" not in briefing and "A counter changed (score, lives or timer?) with: tap x" in briefing
    assert "counter on the screen changed" in memoire.resume(9., p21.ecrire21)
    memoire.exemple(m22.signature22(clics), clics)
    memoire.lecture(10., "100")
    memoire.lecture(20., "160", [m22.signature22(clics)])         # a rise the coach read is a gain
    memoire.inutile(ici, "clicks 480 520 15")
    memoire.inutile(ici, "tap e")
    briefing = memoire.briefing(21., "playing", "", (), "", p21.ecrire21)
    assert "PROVEN (raised the score): clicks 480 520 15" in briefing and "A counter changed" not in briefing
    assert "NEVER_DO: no effect on this screen: tap e" in briefing
    assert "tap x" in memoire.resume(21., p21.ecrire21)           # the coach still gets it, named for what it is


def test_a_key_seen_to_do_nothing_is_forgotten_when_the_screen_is_another_one():
    mouvement, suivi = v22.Mouvement22(), v22.Suivi22()
    for i in range(6):
        suivi.voir(mouvement.voir(petit([])), ("e",) if i else (), .2*i)
    assert suivi.controles() == "e->nothing"
    suivi.ecran()                                                 # that was a menu: the key may steer in play
    assert suivi.controles() == ""
    agent, monde = agent22(), Monde()
    derouler(agent, monde, 30)
    assert agent.cle_vue == agent.memoire.carte.ici["id"]         # the agent tells the tracker of every new screen


# ---- the brief ----

def test_the_keys_of_the_brief_are_read_and_the_risky_ones_are_not_probed():
    controles = "Arrow keys or WASD to move. Space to jump. Press R to restart. Hover a slot and press 1-3 to craft."
    assert p22.touches_brief22(controles) == ["w", "a", "s", "d", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
                                              "Space", "1", "2", "3", "r"]
    assert p22.risquees22(controles) == {"r"} and p22.touches_brief22("Click the cookie.") == []
    assert p22.tenues22(p21.lire21("hold ArrowRight 300")) == ("ArrowRight",)
    assert p22.tenues22(p21.lire21("hold ArrowRight 300; hold ArrowUp 200")) is None
    assert p22.tenues22(p21.lire21("click 500 500")) is None and p22.tenues22([]) == ()
    ops = p21.lire21("move 420 560; tap 2")
    assert [o.nom for o in ops] == ["viser", "appui"] and "move 420 560; tap 2" in p22.ACTEUR22
    action, _, pointeur = p21.compiler21(ops, L, H)
    validate(action.tool, action.params, L, H)
    assert action.tool == "sequence" and pointeur == (round(420*(L-1)/999), round(560*(H-1)/999))


# ---- the loop ----

def test_play_starts_with_the_brief_keys_probed_then_the_model_plays_with_what_was_seen():
    modele = Modele(acteur=lambda n: ("hold ArrowRight 300", "hold ArrowLeft 300")[n//3 % 2])
    agent, monde = agent22(modele, sondage_prudent=False), Monde()
    actions = derouler(agent, monde, 60)
    metas = [a.meta["phase22"] for a in actions]
    sondages = [m for m in metas if m.startswith("sondage")]
    assert sondages and all(m.startswith("sondage: hold ") for m in sondages)
    assert not any(m.startswith("sondage") for m in metas[30:])            # four seconds at most
    assert {m.split()[2] for m in sondages} == {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space"}
    controles = agent.suivi.controles()
    assert all(f"Arrow{a}->{b}" in controles for a, b in (("Right", "right"), ("Left", "left"), ("Up", "up"),
                                                             ("Down", "down"))) and "Space" not in controles
    acteur = [a for a in modele.appels if a["role"] == "acteur"]
    assert acteur and "Observed control effects" in acteur[-1]["texte"] and "PLAYBOOK / MEMORY" in acteur[-1]["texte"]
    assert "Keys this game names: ArrowLeft ArrowRight ArrowUp ArrowDown Space" in acteur[-1]["texte"]
    assert agent.fige == 0 and agent.statistiques["erreurs_inference"] == 0 and not agent.erreurs_vlm
    assert all(max(taille) <= p21.COTE21 for a in acteur for taille in a["tailles"])


def test_the_opening_is_left_by_code_and_its_exit_is_replayed_when_it_comes_back():
    agent, monde = agent22(Modele(coach="STATE: menu\nSCREEN: a title\nSCORE: ?\nPLAN: press Space")), Monde(menu=True)
    actions = derouler(agent, monde, 12)
    assert actions[1].meta["phase22"].startswith("depart: tap Space") and not monde.menu
    assert agent.ecrans[0]["ouverture"] and p21.ecrire21(agent.ecrans[0]["sortie"][0]) == "tap Space"
    assert not any(a["role"] == "acteur" for a in agent.client.appels[:1])
    avant = agent.statistiques["sorties_rejouees22"]
    derouler(agent, monde, 22, t0=2.4)
    monde.menu = True                                            # the game is over: the title is back
    suite = derouler(agent, monde, 6, t0=6.8)
    assert not monde.menu and any(a.meta["phase22"].startswith("depart: tap Space") for a in suite)
    assert agent.statistiques["sorties_rejouees22"] > avant and agent.statistiques["morts22"] == 1
    assert agent.autopsie is None or agent.autopsie >= 6.8


def test_a_screen_taken_for_a_menu_is_cleared_for_good_once_the_coach_sees_play():
    agent = agent22(Modele(coach=COACH.format(score=5)))
    fixe = ecran((20, 20, 40), TITRE)                             # a turn-based board that never moves
    debut = []
    for i in range(4):
        debut.append(agent.step(obs(fixe, .2*i, controles="Click a tile."), []).meta["phase22"])
        agent.coach.fil.join()
    assert agent.ecrans[0]["refute"] and agent.menu is None and debut[0].startswith("depart")
    metas = [agent.step(obs(fixe, 1.+.2*i, controles="Click a tile."), []).meta["phase22"] for i in range(10)]
    assert not any(m.startswith("depart") for m in metas)


def test_a_menu_the_coach_names_is_remembered_with_the_input_that_left_it():
    fin = ecran((60, 10, 10), [((340, 200, 940, 300), (255, 255, 255)), ((540, 420, 740, 500), (60, 200, 90))])
    modele = Modele(acteur="hold ArrowRight 300", coach=COACH.format(score=20))
    agent, monde = agent22(modele, sondage=False), Monde()
    derouler(agent, monde, 20)
    modele.coach = "STATE: over\nSCREEN: game over panel\nSCORE: 20\nDIED: fell in the pit\nPLAN: click Retry"
    modele.acteur = "click 500 640"
    for i in range(30):
        action = agent.step(obs(fin, 4.+.2*i), [])
        agent.coach.fil.join()
        if agent.en_game_over and action.meta["phase22"] == "acteur: click 500 640":
            break
    sortie_t = 4.+.2*(i+1)
    over = [e for e in agent.ecrans if e["genre"] == "over"]
    assert over and not over[0]["ouverture"] and "fell in the pit" in agent.memoire.morts
    assert agent.statistiques["morts22"] == 1 and "fell in the pit" in agent.memoire.briefing(
        10., "over", "", (), "", p21.ecrire21)
    modele.coach, modele.acteur = COACH.format(score=20), "hold ArrowRight 300"
    derouler(agent, monde, 12, t0=sortie_t)
    assert p21.ecrire21(over[0]["sortie"][0]) == "click 500 640"
    rejoue = agent.step(obs(fin, sortie_t+2.6), [])
    suite = [agent.step(obs(fin, sortie_t+2.8+.2*i), []) for i in range(3)]
    assert any(a.meta["phase22"] == "depart: click 500 640" for a in (rejoue, *suite))


def test_the_coach_gets_small_older_pictures_and_the_ledgers_and_an_ended_life_is_read():
    modele = Modele()
    agent, monde = agent22(modele), Monde()
    derouler(agent, monde, 80)
    coach = [a for a in modele.appels if a["role"] == "coach"]
    assert len(coach) >= 2 and "DIED:" in coach[-1]["systeme"]
    assert len(coach[-1]["tailles"]) == 3 and all(max(t) <= p22.COTE_COACH22 for t in coach[-1]["tailles"][:-1])
    assert max(coach[-1]["tailles"][-1]) > p22.COTE_COACH22
    assert "What this game taught so far:" in coach[-1]["texte"] and "RULES:" in coach[-1]["texte"]
    assert agent.memoire.lectures and agent.plan == "keep right" and agent.etat_coach == "playing"


def test_a_cut_reply_loses_its_last_command_and_a_dead_server_is_left_alone():
    agent, monde = agent22(Modele(acteur="hold ArrowRight 200; click 850 2", coupe=True), sondage=False), Monde()
    actions = derouler(agent, monde, 8)
    assert agent.statistiques["coupes22"] >= 1
    assert all("click" not in a.meta["phase22"] for a in actions if a.meta["phase22"].startswith("acteur"))
    panne = Modele(panne=True)
    agent, monde = agent22(panne, sondage=False), Monde()
    derouler(agent, monde, 60)
    acteur = sum(a["role"] == "acteur" for a in panne.appels)
    assert agent.statistiques["disjoncteur22"] >= 1 and 3 <= acteur < 25 and agent.statistiques["erreurs_inference"] == acteur


def test_the_scene_decides_the_program_cut_and_the_picture_size():
    agent, monde = agent22(Modele(acteur="hold ArrowRight 1400"), sondage=False, marques=True), Monde(derive=False)
    calmes = [a.meta["phase22"] for a in derouler(agent, monde, 40)]
    assert calmes.count("engage") >= 20                           # a long program runs to its end
    agent, monde = agent22(Modele(acteur="hold ArrowRight 1400"), sondage=False, marques=True), Monde(derive=False)

    def essaim(i, m):                                             # five things crossing the field
        m.essaim = [((80*k+(37*i+13*k) % 900, 200+70*k, 80*k+(37*i+13*k) % 900+40, 240+70*k), (250, 60, 60))
                    for k in range(5)]
    image = Monde.image
    try:
        Monde.image = lambda self: _avec(image(self), getattr(self, "essaim", ()))
        vifs = [a.meta["phase22"] for a in derouler(agent, monde, 40, pendant=essaim)]
    finally:
        Monde.image = image
    assert vifs.count("engage") < calmes.count("engage") and agent.statistiques["vues_vives22"] >= 1
    acteur = [a for a in agent.client.appels if a["role"] == "acteur"]
    assert any(max(a["tailles"][0]) <= p22.COTE_VIF22 for a in acteur) and p22.LEGENDE22 in acteur[-1]["texte"]


def _avec(image, rectangles):
    dessin = ImageDraw.Draw(image)
    for boite, couleur in rectangles:
        dessin.rectangle(boite, fill=couleur)
    return image


def test_a_new_game_starts_from_nothing_and_options_switch_additions_off():
    agent, monde = agent22(), Monde()
    derouler(agent, monde, 30)
    assert agent.memoire.carte.noeuds and agent.suivi.effets
    agent.step(obs(Monde().image(), 0., brief="Another game."), [])
    assert agent.partie == 2 and not agent.suivi.effets and len(agent.memoire.carte.noeuds) == 1 and not agent.plan
    nu = agent22(marques=False, sondage=False, carte=False)
    metas = [a.meta["phase22"] for a in derouler(nu, Monde(), 30)]
    assert not any(m.startswith("sondage") for m in metas) and not nu.memoire.carte.noeuds
    acteur = [a for a in nu.client.appels if a["role"] == "acteur"]
    assert p22.LEGENDE22 not in acteur[-1]["texte"] and "EXPLORATION" not in acteur[-1]["texte"]
    secours = agent22(Modele(acteur="wait 200", coach="STATE: playing\nSCORE: ?\nPLAN: wait"), sondage=False,
                      secours_code=True)
    metas = [a.meta["phase22"] for a in derouler(secours, Monde(derive=False), 230)]
    assert any(m.startswith("secours") for m in metas[175:]) and not any(m.startswith("secours") for m in metas[:170])
    assert agent22().secours_code is False


# ---- the model server ----

class _Serveur(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        corps = json.dumps({"choices": [{"message": {"content": "tap Space"}, "finish_reason": "length"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def log_message(self, *arguments):
        pass


def test_the_model_server_is_reached_whatever_proxy_the_environment_names(monkeypatch):
    serveur = HTTPServer(("127.0.0.1", 0), _Serveur)
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{serveur.server_port}/v1/chat/completions"
        for nom in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(nom, raising=False)
        monkeypatch.setattr(urllib.request, "_opener", None)     # the proxies are read when the opener is first built
        for nom in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(nom, "http://127.0.0.1:9")       # a proxy that answers nothing
        image = ecran((0, 0, 0)).resize((64, 36))
        assert p22.Client22(url).demander22("s", [image], "t", 8, ligne=True) == ("tap Space", True)
        with pytest.raises(Exception):
            p21.Client21(url).demander("s", [image], "t", 8, ligne=True)
    finally:
        serveur.shutdown()


# ---- the source the notebooks carry ----

def test_the_assembled_source_runs_under_the_bench_instrumentation_and_no_name_is_defined_twice():
    code = code22()
    assert "from agent" not in code and "__future__" not in code
    noms = {}
    for module in MODULES22:
        for noeud in ast.parse((RACINE/module).read_text(encoding="utf8")).body:
            cibles = ([noeud.name] if isinstance(noeud, (ast.FunctionDef, ast.ClassDef)) else
                      [c.id for c in getattr(noeud, "targets", ()) if isinstance(c, ast.Name)])
            for nom in cibles:
                assert noms.setdefault(nom, module) == module, (nom, noms[nom], module)
    espace = {}
    exec(compile(code+INSTRUMENTATION13+INSTRUMENTATION14+INSTRUMENTATION19, "bras22.py", "exec"), espace)
    agent = espace["Agent"]()
    agent.client = Modele()
    agent.coach.client = agent.client
    monde, metas = Monde(), []
    for i in range(30):
        action = agent.step(obs(monde.image(), 6+.2*i), [])
        validate(action.tool, action.params, L, H)
        monde.jouer(action)
        metas.append(action.meta)
    banc = [m["banc_phase13"] for m in metas if "banc_phase13" in m]
    assert banc and banc[-1]["compteurs"]["decisions"] == 28 and banc[-1]["compteurs"]["reponses"] >= 1
    assert banc[-1]["acteur_ms"] and set(banc[-1]["etats_banc19"]) <= {"PLAYING", "MENU"}
    variante = code22(**VARIANTES22["22-sans-marques"])
    espace = {}
    exec(compile(variante, "bras22b.py", "exec"), espace)
    assert espace["Agent"]().marques is False and espace["Agent"]().sondage is True


def test_nothing_in_the_agent_names_a_game_and_phase_21_is_untouched():
    for module in MODULES22[1:]:
        source = (RACINE/module).read_text(encoding="utf8").lower()
        for nom in JEUX:
            assert nom not in source, (module, nom)
    # the frozen reference arm, byte for byte as at 2cf5d7d
    assert hashlib.sha256((RACINE/"agent/phase21.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == \
        "bc939f836f6cee63c89a10ac2067fc87fc14720b4126721da1f86a30f2f8d57a"
    assert MOTEUR_A22["remplacer"]["--context-length"] == ["16384"]
    assert {k: v for k, v in MOTEUR_A22["remplacer"].items() if k != "--context-length"} == MOTEUR_A20["remplacer"]
    assert "--context-length" not in MOTEUR_A20["remplacer"] and MOTEUR_A22["nom"] != MOTEUR_A20["nom"]


@avec_source
def test_the_qualification_notebook_serves_the_phase_22_source_and_fits_a_push(tmp_path):
    e = preparer_qualification22(SOURCE, tmp_path, "test", racine=Path.cwd())
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    fichier = tmp_path/meta["code_file"]
    nb = json.loads(fichier.read_text())
    assert [c["id"] for c in nb["cells"]] == ["phase19-chrono", "phase20-prechauffe", "gga-setup", "gga-phase19"]
    assert meta["is_private"] and not meta["enable_internet"] and fichier.stat().st_size < 600_000
    assert e["bras"] == {"22": empreinte20(code22())} and "8192" in nb["cells"][-1]["source"]


def test_prefix_is_stable_in_the_real_client_wire_order():
    charges = []
    def ouvrir(requete, timeout):
        charges.append(json.loads(requete.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":"tap Space"}}]}')
    a = agent22(p22.Client22(ouvrir=ouvrir))
    a.touches_brief = ["Space"]
    a._acteur22(ecran((61,33,12)), {"controls":"Press Space"}, 2., "", 0, False)
    a.memoire.compteur(2.2,[],"Space")
    a._acteur22(ecran((72,18,11)), {"controls":"Press Space"}, 2.2, "", 0, False)
    messages = [p["messages"][1]["content"] for p in charges]
    assert [x["type"] for x in messages[0]] == ["text","text","image_url","text"]
    assert json.dumps(messages[0][:2],sort_keys=True).encode()==json.dumps(messages[1][:2],sort_keys=True).encode()
    assert messages[0][-1]["text"] != messages[1][-1]["text"] or messages[0][2] != messages[1][2]
    a._noter22("STATE: playing\nMECHANIC: Space jumps\nPLAN: tap Space",3.,3.,0)
    a._acteur22(ecran((75,21,11)), {"controls":"Press Space"}, 3., "", 0, False)
    assert charges[-1]["messages"][1]["content"][0]==messages[0][0]
    assert charges[-1]["messages"][1]["content"][1]!=messages[0][1]


def test_visual_restart_and_flash_require_a_distinct_return_to_active_opening():
    opening = np.tile(np.array([[20,140],[150,70]]),(50,80)).astype(np.uint8)
    opening = np.repeat(opening[:,:,None],3,axis=2)
    other = np.full_like(opening,235)-opening
    flash = np.zeros_like(opening)
    def image(a):
        return m22.empreinte22(Image.fromarray(a))
    for variant in ("direct","flash"):
        r = m22.Reprise22()
        assert not r.voir(1.,opening,image(opening),0.,True,.10)
        assert not r.voir(2.,opening,image(opening),0.,True,.10)
        assert not r.voir(8.,other,image(other),.31,True,.10)
        if variant=="flash":
            assert not r.voir(8.2,flash,image(flash),.61,False,.10)
        assert r.voir(8.4,opening,image(opening),.31,False,.10) == (
            "flash_restart" if variant=="flash" else "opening_return")


def test_coach_score_collapse_and_sdk_relaunch_clear_life_not_game():
    a = agent22(sondage=False)
    a.jeu_t = 3.
    a.memoire.apprendre("jump")
    a.memoire.lecture(4.,"100")
    a.memoire.lecture(5.,"150")
    a.images.extend((t,jpeg(ecran((54,34,11)))) for t in (8.4,9.2,9.8,10.))
    a._noter22("STATE: playing\nSCORE: 20",10.,10.,0)
    assert a.vie == 1 and a.causes_reprise == {"score_drop":1}
    assert a.memoire.meilleure_vie[0] == 150 and a.memoire.appris==["jump"]
    assert a.memoire.pic_vie == 20
    assert [t for t,_ in a._vues_coach22(10.,10.)] == [8.4,9.2,9.8,10.]
    partie = a.partie
    a.pas, a.dernier_t = 2,10.
    a.brief = "Reach the flag."
    a.step(obs(ecran((20,30,40)), 20., {"dropped":[{"code":"relaunch"}]}), [])
    assert a.partie == partie and a.memoire.appris == ["jump"]
    assert a.vie == 2 and a.causes_reprise["sdk_reload"] == 1


def test_two_clean_views_and_omitted_keyboard_grid():
    a = agent22()
    image = ecran((19,54,94))
    a.scene = p22.Scene22(bouge=True,cases=80)
    a.images.extend([(4.4,jpeg(image)), (5.,jpeg(image))])
    a._acteur22(image, {}, 5., "", 0, True)
    appel = a.client.appels[-1]
    assert [max(x) for x in appel["tailles"]] == [384,768]
    assert a._vue(image,768).getpixel((100,100))==(19,54,94)
    assert a._vue(image,768).tobytes() != a._vue(image,768,grille=True).tobytes()
    a.scene = p22.Scene22(delta=0.,bouge=False)
    a._acteur22(image, {}, 6., "", 0, False)
    assert [max(x) for x in a.client.appels[-1]["tailles"]] == [1024]


def test_safe_control_probes_and_timeout_not_journalled():
    assert "trust it over the brief" not in p22.ACTEUR22
    a = agent22(Modele(panne=True))
    a.jeu_t, a.sondes_touches = 2.,["ArrowRight"]
    a.scene = p22.Scene22(delta=0.,bouge=False)
    a.journal.extend({"mode":"acteur","ops":True,"t":t,"change":0.,"actif":0.} for t in (2.,2.2))
    a.camera_recente.extend([True,True])
    assert not a._sonder(2.4)
    a.camera_recente.clear()
    assert a._sonder(2.4)=="hold ArrowRight 250"
    a = agent22(Modele(panne=True),sondage=False)
    image = ecran((30,70,90))
    for i in range(10):
        a.step(obs(image,i*.2,controles="Use arrow keys."),[])
    assert not a.journal and not a._boucle()
    assert a.statistiques["erreurs_inference"]>0


def test_incremental_rules_and_test_refutation():
    a = agent22()
    a.touches_brief = ["Space"]
    a._noter22("STATE: playing\nSCORE: 0\nMECHANIC: Space jumps\nTEST: tap Space => door highlights",1.,1.,0)
    assert a.memoire.experience and a.memoire.experience["commande"]=="tap Space"
    a.memoire.verifier_test(3., {"t":2., "cmd":"tap Space", "change":0.})
    a.memoire.verifier_test(13.)
    assert a.memoire.tests["tap space"][0] == "REFUTED"
    a._noter22("STATE: playing\nSCORE: 0\nMECHANIC: Walls block\nTEST: tap Space => door lights",14.,14.,0)
    assert a.memoire.experience is None
    assert a.memoire.appris == ["Space jumps","Walls block"]
    a._noter22("STATE: playing\nSCORE: 10\nBEST_STRAT: Keep moving",17.,17.,0)
    a._noter22("STATE: playing\nSCORE: 10\nBEST_STRAT: Wait forever",18.,18.,0)
    assert a.memoire.meilleure_strategie == "Keep moving"
    assert len(a.memoire.playbook("playing",a.plan,p21.ecrire21))<=800


def test_gpu_plan_keeps_reserve_and_rejects_an_unqualified_submission():
    from notebooks.generer_phase22 import MOTEUR_SUR22, budget_gpu22

    assert MOTEUR_SUR22 == MOTEUR_A20
    plan = budget_gpu22(108000,0,qualifications=(1080,1080),bancs=(5400,))
    assert plan["prevision_s"]==7560 and plan["reserve_apres_s"]==100440
    complet = budget_gpu22(108000,0,qualifications=(1080,)*3,bancs=(5400,))
    assert complet["prevision_s"] == 8640 and complet["reserve_apres_s"] == 99360
    with pytest.raises(ValueError,match="plancher"):
        budget_gpu22(108000,0,qualifications=(1080,)*4,bancs=(5400,))
    with pytest.raises(ValueError,match="réserve"):
        budget_gpu22(22000,0,bancs=(5400,))
    with pytest.raises(ValueError,match="un banc"):
        budget_gpu22(108000,0,bancs=(5400,),bancs_phase=1)
    with pytest.raises(ValueError,match="Save & Run"):
        budget_gpu22(108000,0,soumissions=1)
    with pytest.raises(ValueError,match="sans consommation"):
        budget_gpu22(108000,0,qualifications=(1080,),aujourd_hui_interdit=True)


@avec_source
def test_the_compact_notebook_uses_only_core_games_and_both_phase_22_arms(tmp_path):
    from evaluation.banc_elargi22 import JEUX_CORE22
    from evaluation.score_public_phase13 import JEUX_SCORE13
    from notebooks.generer_phase22 import preparer_banc_compact22

    slug = "test-compact-22"
    preuve = preparer_banc_compact22(SOURCE,tmp_path,"test",slug=slug)
    nb = json.loads((tmp_path/(slug+".ipynb")).read_bytes())
    for cellule in nb["cells"]:
        if cellule["cell_type"] == "code":
            compile(cellule["source"],cellule["id"],"exec")
    assert len(JEUX_CORE22) == 9 and not set(JEUX_CORE22) & set(JEUX_SCORE13)
    assert preuve["bras"] == {"22-top":empreinte20(code22()),"22-plus":empreinte20(code22(preset="22-plus"))}
    assert preuve["timeout_gpu_s"] == 5400



def test_playbook_keeps_three_proven_inputs_and_death_causes():
    memoire = m22.Memoire22()
    memoire.gains.update({"ArrowUp": 8, "ArrowDown": 6, "Space": 4, "Enter": 2})
    for touche in memoire.gains:
        memoire.exemple(touche,p21.lire21(f"tap {touche}"))
    memoire.cause(5.,"fell into a pit")
    for n in range(5):
        memoire.apprendre(f"Rule {n} " + "x"*72,limite=5)
    playbook = memoire.playbook("playing","Try a new route",p21.ecrire21)
    assert "PROVEN: tap ArrowUp | tap ArrowDown | tap Space" in playbook
    assert "tap Enter" not in playbook
    assert "NEVER_DO: fell into a pit (x1)" in playbook


def test_failed_inputs_follow_the_screen_without_changing_the_prefix():
    requetes = []
    def ouvrir(requete, timeout):
        requetes.append(json.loads(requete.data)["messages"][1]["content"])
        return io.BytesIO(b'{"choices":[{"message":{"content":"tap Space"}}]}')

    a = agent22(p22.Client22(ouvrir=ouvrir))
    a.memoire.gains.update({"ArrowUp":1})
    a.memoire.exemple("ArrowUp",p21.lire21("hold ArrowUp 250"))
    a.memoire.inutile(1,"hold ArrowUp 250")
    a.memoire.inutile(1,"tap ArrowLeft")
    a.memoire.inutile(2,"tap ArrowRight")
    for cle in (1,2):
        a._acteur22(ecran((43,54,65)),{},float(cle),"",cle,False)
    premier, second = requetes
    assert premier[:2] == second[:2]
    assert "PROVEN: hold ArrowUp 250" in premier[1]["text"]
    assert "no effect on this screen: tap ArrowLeft" in premier[-1]["text"]
    assert "no effect on this screen: tap ArrowRight" in second[-1]["text"]
    assert "hold ArrowUp" not in premier[-1]["text"]
    assert "tap ArrowLeft" not in second[-1]["text"]


@pytest.mark.parametrize("flash,reprise", [(False,{}),(True,{"flash_restart":1})])
def test_known_rooms_keep_their_life_on_a_return_unless_there_was_a_flash(flash, reprise):
    a = agent22(sondage=False)
    debut = ecran((19,43,61), [((100,100,1000,350),(200,100,42))])
    autre = ecran((133,185,173), [((100,500,1100,710),(18,26,47))])
    def petit(image):
        return v22.analyse22(image).astype(np.uint8)
    def empreinte(image):
        return m22.empreinte22(Image.fromarray(petit(image)))

    a.reprise.voir(1.,petit(debut),empreinte(debut),0.,True,p22.RUPTURE21)
    a.reprise.voir(7.,petit(autre),empreinte(autre),.4,True,p22.RUPTURE21)
    premier = a.memoire.carte.voir(empreinte(debut),1.)
    deuxieme = a.memoire.carte.voir(empreinte(autre),7.,"ArrowRight")
    a.memoire.carte.voir(empreinte(debut),7.2,"ArrowLeft")
    a.memoire.carte.voir(empreinte(autre),7.4,"ArrowRight")
    assert deuxieme["vers"]["ArrowLeft"][premier["id"]]
    a.cadre.plein, a.pas, a.jeu_t, a.coach_t = True,8,1.,7.
    a.brief, a.dernier_t = "Reach the flag.",7.4
    a.mouvement.avant = petit(autre).astype(np.int16)
    if flash:
        a.step(obs(ecran((0,0,0)),8.),[])
    a.step(obs(debut,8.2),[])
    assert a.causes_reprise == reprise
    assert a.vie == len(reprise)


def test_playbook_refreshes_when_the_agent_leaves_a_known_menu():
    a = agent22(sondage=False)
    titre = ecran((16,18,24),TITRE)
    terrain = ecran((100,80,30),[((80,80,150,150),(80,250,110))])
    a.ecrans = [{"ecran":p21.Ecran21(titre),"genre":"menu","refute":False,"ouverture":False,"sortie":None}]
    a.menu, a.etat_coach = 0,"menu"
    a._acteur22(titre,{},4.,"",0,False)
    assert "STATE: menu" in a.bloc_memoire
    fixe = a.bloc_fixe
    a.ecran_vu = p21.Ecran21(terrain)
    assert a._menus(4.2) is None
    a._acteur22(terrain,{},4.2,"",1,False)
    assert "STATE: playing" in a.bloc_memoire and a.bloc_fixe == fixe
    a.etat_coach = "over"
    a._acteur22(terrain,{},4.4,"",1,False)
    assert "STATE: over" in a.bloc_memoire


def test_pointer_graduations_are_only_announced_on_pointer_games():
    for souris in (False,True):
        a = agent22()
        a.avec_souris = souris
        a._acteur22(ecran((19,54,94)),{},1.,"",0,False)
        appel = a.client.appels[-1]
        assert "magenta" not in appel["systeme"]
        assert ("Edge graduations" in a.bloc_fixe) is souris


def test_motion_marks_preserve_the_scene_and_produce_rgb():
    fond = Image.new("RGB",(96,72),(31,62,93))
    suivi = v22.Suivi22()
    suivi.avatar = {"x":.5,"y":.5,"l":.2,"h":.2,"t":1.}
    marque = v22.marquer22(fond,None,fond.size,suivi,v22.Scene22(),1.)
    assert marque.mode == "RGB"
    assert marque.getpixel((1,1)) == (31,62,93)
    assert marque.getpixel((48,36)) == (31,62,93)
    assert marque.tobytes() != fond.tobytes()
    p22.Client22._image(marque)


@pytest.mark.parametrize("action,resultat", [
    ("hold ArrowRight 500; click 450 250","REFUTED"),
    ("hold ArrowRight 500; click 550 250","NOT_TRIED"),
    ("click 450 250; hold ArrowRight 500","NOT_TRIED"),
])
def test_experiment_matches_the_action_without_its_hold_duration(action,resultat):
    m = m22.Memoire22()
    m.lecture(1.,"0")
    commande = "hold ArrowRight 300; click 450 250"
    m.proposer(commande+" => opens panel",2.,commande)
    m.verifier_test(3.,{"t":2.5,"cmd":action,"change":0.})
    m.verifier_test(14.)
    assert m.tests[commande.casefold()][0] == resultat


def test_playbook_preserves_whole_priority_fields_and_recent_rules():
    m = m22.Memoire22()
    m.lecture(1.,"0")
    m.proposer("tap Space => " + "x"*125,1.,"tap Space")
    for n in range(5):
        m.apprendre(f"RULE-{n} " + "r"*75,limite=5)
    for n in range(2):
        m.cause(n,f"cause {n} " + "m"*62)
    for n in range(3):
        m.gains[f"key-{n} "+"b"*41] = 3-n
    m.meilleure_vie = (190,("a"*38,"b"*38,"c"*38))
    m.meilleure_strategie = "s"*96
    plan = "go the long way around " + "p"*145 + " and close the gate"
    texte = m.playbook("playing",plan,p21.ecrire21,t=2.,exploration="visit room two " + "e"*108)
    assert len(texte) <= 800
    assert "PLAN: "+plan in texte.splitlines()
    for champ in ("STATE:","PROVEN:","NEVER_DO:","TEST:","EXPLORATION:"):
        assert any(ligne.startswith(champ) for ligne in texte.splitlines()), champ
    m.experience = None
    m.morts.clear()
    m.meilleure_vie = None
    rules = m.playbook("playing",plan,p21.ecrire21)
    assert "RULE-4" in rules and "RULE-0" not in rules


@pytest.mark.parametrize("souris,autorise", [(False,False),(True,True)])
def test_coach_test_filters_move_on_keyboard_games(souris,autorise):
    a = agent22()
    a.avec_souris = souris
    a._noter22("SCORE: 0\nTEST: move 550 490 => reveal tile",1.,1.,0)
    assert (a.memoire.experience is not None) is autorise


@pytest.mark.parametrize("touche,autorise", [("ArrowUp",True),("z",True),("4",True),("r",False),
                                           ("Escape",False),("p",False),("Tab",False),("F2",False)])
def test_coach_allows_unlisted_standard_keys_but_never_risky_ones(touche,autorise):
    a = agent22()
    a.touches_brief = ["p", "r", "Escape", "Tab"]
    a.risques22 = p22.risquees22("Press R to restart.")
    a._noter22(f"SCORE: 0\nTEST: tap {touche} => reveal tile",1.,1.,0)
    assert (a.memoire.experience is not None) is autorise


def test_coach_cannot_emit_risky_keys_via_typed_text():
    a = agent22()
    a._noter22("SCORE: 0\nTEST: type q => reveal tile",1.,1.,0)
    assert a.memoire.experience is None


def test_plus_preset_and_standalone_flags_keep_the_default_clean():
    noms = ("reflexion_calme","coach_adaptatif","visee_clic","fenetre_vues_large",
            "degel_boucle","feedback_causal","cadence_arcade","garde_latence_vues")
    assert all(getattr(agent22(),n) is False for n in noms)
    assert all(getattr(agent22(preset="22-plus"),n) is True for n in noms)
    a = agent22(visee_clic=True)
    assert [getattr(a,n) for n in noms] == [False,False,True,False,False,False,False,False]


def test_short_reflection_is_bounded_and_preserves_static_prompt_sections():
    messages = []
    def ouvrir(requete, timeout):
        data = json.loads(requete.data)
        messages.append(data)
        reponse = "THINK: Take the upper route.\ncMd: tap ArrowUp; tap Space" if len(messages)==1 else "tap Enter"
        return io.BytesIO(json.dumps({"choices":[{"message":{"content":reponse}}]}).encode())
    a = agent22(p22.Client22(ouvrir=ouvrir),reflexion_calme=True)
    a.jeu_t = 1.
    a.temps_calmes22.extend([True]*3)
    assert not a._jeu_calme22(2.)
    a.preuve_jeu_t22 = 1.8
    assert a._jeu_calme22(2.)
    a.coach_ecran_t22 = 1.9
    assert not a._jeu_calme22(2.)
    a.preuve_jeu_t22 = 1.95
    image = ecran((19,54,94))
    assert a._acteur22(image,{},2.,"",0,False) == "tap ArrowUp; tap Space"
    assert messages[-1]["max_tokens"] == 160
    assert messages[-1].get("stop") is None
    assert messages[-1]["chat_template_kwargs"]["enable_thinking"] is False
    assert "THINK:" in messages[-1]["messages"][1]["content"][-1]["text"]
    assert a._acteur22(image,{},2.2,"",0,False) == "tap Enter"
    a.temps_calmes22.append(False)
    a._acteur22(image,{},2.4,"",0,True)
    assert messages[-1]["max_tokens"] == p22.ACTEUR_JETONS22 and "stop" not in messages[-1]
    assert messages[0]["messages"][1]["content"][:2]==messages[-1]["messages"][1]["content"][:2]
    assert p22.lire_reflexion22("THINK: choose carefully\ntap ArrowUp")=="tap ArrowUp"
    assert len(p21.lire21(p22.lire_reflexion22("CMD: "+"; ".join(["tap Space"]*7))))==5
    assert p22.lire_reflexion22("CMD: tap Space; tap Ar",True)=="tap Space"


def test_autonomous_motion_cancels_the_held_reflection_plan(monkeypatch):
    a = agent22(reflexion_calme=True,sondage=False)
    a.jeu_t, a.pas, a.coach_t = 1.,5,2.
    a.temps_calmes22.extend([True]*3)
    a._envoyer(p21.lire21("hold ArrowUp 900; tap Space"),"acteur",L,H,1.8,0,reflexion=True)
    o = obs(ecran((30,70,90)),2.)
    o.program_left_s = .8
    monkeypatch.setattr(a.suivi,"mobiles",lambda t:[{}])
    monkeypatch.setattr(a.suivi,"contact",lambda t:None)
    action = a.step(o,[])
    assert action.tool == "wait" and action.params["release_inputs"] is True
    assert not a._jeu_calme22(2.) and a.rupture_plan22 == 1


def test_adaptive_coach_cadence_and_light_vs_postmortem_payloads():
    a = agent22(coach_adaptatif=True)
    image = jpeg(ecran((31,62,93)))
    a.jeu_t = 1.
    a.images.extend((t,image) for t in (8.,12.))
    a._conseiller22({},11.9,0.,"",1)
    assert not a.client.appels
    a._conseiller22({},12.,0.,"",1)
    a.coach.fil.join()
    assert a.client.appels[-1]["jetons"] == 170
    assert [max(x) for x in a.client.appels[-1]["tailles"]] == [512,768]
    a.coach_ecran_t22 = 26.
    assert not a._raison_coach22(27.9,0.,1)
    assert a._raison_coach22(28.,0.,1) == "routine"
    a.coach_demarrages22 = 2
    for dernier, prochain in ((42.,87.),(130.,190.)):
        a.coach_t = dernier
        a.coach_ecran_t22 = prochain-2.
        a.memoire.carte.nouveau_t = prochain-2.
        assert not a._raison_coach22(prochain-.1,0.,1)
        assert a._raison_coach22(prochain,0.,1)=="routine"
    a.coach_ecran_t22 = 192.
    a.images.extend((t,image) for t in (210.4,211.2,211.8,212.))
    assert a._raison_coach22(212.,0.,1) == "stagnation"
    a.autopsie = 212.
    a.coach_t = 211.9
    a._conseiller22({},212.,0.,"",1)
    a.coach.fil.join()
    assert a.client.appels[-1]["jetons"] == 280
    assert [max(x) for x in a.client.appels[-1]["tailles"]] == [512,512,512,1024]


def test_recent_accepted_pointer_has_a_crosshair_outside_the_cached_prefix(monkeypatch):
    messages = []
    def ouvrir(requete, timeout):
        messages.append(json.loads(requete.data)["messages"][1]["content"])
        return io.BytesIO(b'{"choices":[{"message":{"content":"tap Space"}}]}')
    a = agent22(p22.Client22(ouvrir=ouvrir),visee_clic=True)
    a.avec_souris = True
    image = ecran((70,85,97))
    o = obs(image,1.)
    o.held = {"pointer":[L//2,H//2]}
    a._acteur22(image,{},1.,"",0,False)
    a.cible_emise22 = True
    a._observer_cible22(o,{"ok":True},1.2,False)
    marques = []
    def croix(vue,cible):
        marques.append(cible)
        sortie = v22.viseur22(vue,cible)
        x,y = (round(v*(cote-1)/999) for v,cote in zip(cible,vue.size))
        assert sortie.getpixel((x,y)) == vue.getpixel((x,y))
        assert sortie.tobytes() != vue.tobytes()
        return sortie
    monkeypatch.setattr(p22,"viseur22",croix)
    a._acteur22(image,{},1.4,"",0,False)
    assert len(marques)==1 and "Last pointer target" in messages[-1][-1]["text"]
    assert messages[0][:2] == messages[1][:2]
    a.avec_souris = False
    a._acteur22(image,{},1.6,"",0,False)
    a.avec_souris = True
    a._acteur22(image,{},4.4,"",0,False)
    a._observer_cible22(o,{"ok":True},4.6,True)
    a._acteur22(image,{},4.8,"",0,False)
    assert len(marques)==1


def test_wide_view_window_selects_the_closest_fresh_frame_and_logs_its_age():
    image = ecran((29,54,84))
    for plus in (False,True):
        a = agent22(fenetre_vues_large=plus)
        a.scene = p22.Scene22(bouge=True,cases=80)
        a.images.extend([(4.1,jpeg(image)), (5.,jpeg(image))])
        a._acteur22(image,{},5.,"",0,True)
        assert len(a.client.appels[-1]["tailles"]) == (2 if plus else 1)
        if plus:
            assert list(a.dt_vues22)==[.9]
            a.images.extend([(5.42,jpeg(image)),(5.68,jpeg(image)),(6.,jpeg(image))])
            a._acteur22(image,{},6.,"",0,True)
            assert a.dt_vues22[-1]==.58


def test_multiline_actor_reply_does_not_stop_on_a_leading_newline():
    messages = []
    def ouvrir(requete, timeout):
        messages.append(json.loads(requete.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {
            "content": "\n\nTHINK: move safely\n\n```text\n- Action: tap Enter\n```"},
            "finish_reason": "stop"}]}).encode())
    a = agent22(p22.Client22(ouvrir=ouvrir))
    assert a._acteur22(ecran((30,70,90)), {}, 3., "", 0, False) == "tap Enter"
    assert "stop" not in messages[0] and messages[0]["max_tokens"] == 64
    assert a.statistiques["reponse_vide"] == 0
    assert p22.extraire_commande22("tap Space\nCMD: tap Enter\nCMD: tap ArrowUp") == "tap ArrowUp"


def test_rejected_cross_field_death_does_not_end_the_life():
    a = agent22()
    a.jeu_t = 1.
    a._noter22("STATE: playing\nDIED:\nTEST: none\nPLAN: explore", 9., 9., 0)
    a._noter22("DIED: SCORE: 4\nPLAN: explore", 18., 18., 0)
    assert a.vie == 0 and not a.memoire.morts and a.autopsie is None
    assert a.statistiques["died_rejetes22"] == 2 and a.plan == "explore"


def test_game_over_persists_without_rearming_and_blocks_a_failed_exit():
    a = agent22(sondage=False)
    a.pas, a.jeu_t, a.coach_t = 7, 1., 10.
    image = ecran((20,20,40), TITRE)
    a.ecran_vu = p21.Ecran21(image)
    a._noter22("STATE: over\nDIED: hit a hazard", 10., 10., 0)
    a._envoyer(p21.lire21("click 500 450"), "acteur", L, H, 10.1, 0)
    for t in (10.4, 20., 30.):
        a.step(obs(image,t,{"ok": True}), [])
        a._noter22("STATE: over\nDIED: hit a hazard", t,t,a.cle_vue)
        assert a.vie == 1 and a.jeu_t is None and a.en_game_over
    assert "click 500 450" in a.memoire.sans_effet[0]
    partie = ecran((130,160,40), [((230,260,440,450), (230,60,15))])
    a.step(obs(partie,31.,{"ok":True}), [])
    assert a.en_game_over and a.jeu_t is None
    a._noter22("STATE: playing",31.05,31.05,a.cle_vue)
    assert a.en_game_over and a.jeu_t is None
    a.ecran_coach = (a.ecran_vu, a.cle_vue)
    a._noter22("STATE: playing",31.1,31.1,a.cle_vue)
    a.step(obs(partie,31.2,{"ok":True}), [])
    assert not a.en_game_over and a.jeu_t == 31.2


@pytest.mark.parametrize("texte", ["tap ArrowUp", "hold ArrowUp 200; hold ArrowRight 200", "click 500 450"])
def test_applied_input_confirms_calm_play_including_taps_sequences_and_pointer(texte, monkeypatch):
    a = agent22(reflexion_calme=True, sondage=False, carte=False, redemarrages=False)
    a.pas, a.jeu_t, a.coach_t = 6, 1., 4.
    a.temps_calmes22.extend((True, True))
    image = ecran((30,70,90))
    a.images.append((4.,jpeg(image)))
    a._envoyer(p21.lire21(texte), "acteur", L,H,4.,0)
    observation = obs(image,4.2,{"ok":True,"frame":81})
    observation.frame = 84
    monkeypatch.setattr(a.mouvement,"voir",lambda p:p22.Scene22(delta=.0015,bouge=True))
    a.step(observation, [])
    assert a.preuve_jeu_t22 == 4.2 and a._jeu_calme22(4.2)
    assert v22.touches_intervalle22([
        {"start_frame": 81,"end_frame": 83,"keys": ["ArrowUp"]},
        {"start_frame": 83,"end_frame": 88,"keys": ["ArrowRight"]},
    ], 82, 87) == ("ArrowRight",)


def test_coach_test_is_normalized_before_display_and_following():
    a = agent22()
    a._noter22("SCORE: 0\nTEST: hold ArrowLeft 5000 => opens the path",10.,10.,0)
    assert a.memoire.experience["texte"] == "hold ArrowLeft 800 => opens the path"
    assert "run its exact command once" in p22.ACTEUR22
    a.memoire.verifier_test(11.,{"t":11.,"cmd":"hold ArrowLeft 500","change":0.})
    a.memoire.verifier_test(22.)
    assert a.memoire.tests["hold arrowleft 800"][0] == "REFUTED"
    assert p21.ecrire21(p22.normaliser_test22("press X")) == "tap x"
    assert p21.ecrire21(p22.normaliser_test22("ArrowLeft+ArrowUp")) == "hold ArrowLeft+ArrowUp 400"


def test_degel_raises_temperature_and_alternative_never_replays_the_failed_input():
    messages = []
    def ouvrir(requete, timeout):
        messages.append(json.loads(requete.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":""}}]}')
    a = agent22(p22.Client22(ouvrir=ouvrir),degel_boucle=True)
    a.touches_brief = ["ArrowLeft","ArrowRight"]
    ops = p21.lire21("hold ArrowLeft 300")
    for t in range(4):
        a._envoyer(ops,"acteur",L,H,t,1)
        a.suivant["change"], a.suivant["actif"] = .001,1.
    a.memoire.inutile(1,"hold ArrowLeft 600")
    a._acteur22(ecran((20,22,25)),{},5.,"",1,False)
    assert messages[-1]["temperature"] == .55 and a.statistiques["degel_boucle22"] == 1
    repli, mode = a._repli22(1)
    assert mode == "alternative" and p21.ecrire21(repli) == "tap ArrowRight"


def test_causal_feedback_has_four_bands_and_signed_score_changes():
    a = agent22(feedback_causal=True)
    for t, delta in enumerate((.0005,.003,.034,.16)):
        a._envoyer(p21.lire21("tap Space"),"acteur",L,H,t,1)
        a.suivant["change"], a.suivant["score_delta"] = delta, (1 if t==2 else -1 if t==3 else 0)
    rapport = a._journal_acteur22(4)
    for ligne in ("NO VISUAL EFFECT","TINY CHANGE (0.3%)","MOVED / CHANGED (3.4%) + SCORE UP",
                  "NEW SCREEN / BIG SHIFT - SCORE DROP"):
        assert ligne in rapport


def test_arcade_cadence_changes_only_the_dynamic_block():
    messages = []
    def ouvrir(requete, timeout):
        messages.append(json.loads(requete.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":"tap Enter"}}]}')
    a = agent22(p22.Client22(ouvrir=ouvrir),cadence_arcade=True)
    image = ecran((30,70,90))
    a._acteur22(image,{},2.,"",0,False)
    a._acteur22(image,{},3.,"",0,True)
    ancien, nouveau = [p["messages"][1]["content"] for p in messages]
    assert ancien[:2] == nouveau[:2]
    assert "FAST ACTION" not in ancien[-1]["text"] and "150-400 ms" in nouveau[-1]["text"]


def test_latency_guard_resizes_then_drops_the_second_view(monkeypatch):
    modele = Modele()
    a = agent22(modele,garde_latence_vues=True)
    image = ecran((30,70,90))
    a.images.extend(((1.4,jpeg(image)), (2.,jpeg(image))))
    a.scene.bouge = True
    a.latences_acteur22.extend([600.]*6)
    monkeypatch.setattr(a.suivi,"contact",lambda t:1.)
    a._acteur22(image,{},2.,"",0,True)
    assert tuple(map(max,modele.appels[-1]["tailles"])) == (256,768)
    a.latences_acteur22.extend([950.]*6)
    a._acteur22(image,{},2.,"",0,True)
    assert tuple(map(max,modele.appels[-1]["tailles"])) == (768,)
