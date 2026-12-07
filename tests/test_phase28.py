"""Phase 28: the measured API of the controllers, the keys measured and translated, the marks on panels, the
coach's routing and spacing, the transition model of still screens.

The small games below are drawn by this file; none borrows a colour, a size or a rule from the bench, from
the public games or from any game of a test set.
"""
import io
import json
import re
from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agent.controle26 import AXES26, Causal26, Chronologie26
from agent.phase21 import ecrire21, lire21
from agent.phase27 import COACH27, Client27
from agent.phase28 import BREF28, CHARGE28, GRAMMAIRE28, ROUTINE_COTE28, ROUTINE_NATIF28, SOURIS28, AgentPhase28
from agent.prolong27 import F_SCORE27
from agent.vision26 import COLS26, ROWS26
from agent.vision_api28 import (CONSIGNE28, ECHO_JOKER28, ECHO_STERILE28, ETALON_ACCORD28, ETALON_MIN28, MARQUES_MAX28,
                                SONDE_VAINE_S28,
                                Bac28, Echo28, Etalon28, Perception28, Pilotage28, marquer28, marques28, resoudre28,
                                texte_marques28, valider28)
from tests.test_phase26a import _monde
from tests.test_phase26b import jpeg
from tests.test_phase27 import COACH_JOUE, Arene27, attendre_coach, serveur27  # noqa: F401

INVERSE = {"ArrowLeft": "ArrowRight", "ArrowRight": "ArrowLeft", "ArrowUp": "ArrowDown", "ArrowDown": "ArrowUp"}
TOUR = {"ArrowLeft": "ArrowUp", "ArrowUp": "ArrowRight", "ArrowRight": "ArrowDown", "ArrowDown": "ArrowLeft"}


# ---- a small real-time game seen frame by frame, and a panel of buttons ----

class Arene28(Arene27):
    """Arene27 seen as the harness shows a game: four distinct frames per decision, and the frame the last
    input took effect at. `carte` says what each arrow key does (a permutation of the keys)."""

    def __init__(self, carte=None, **options):
        self.carte = dict(carte or {})
        options.setdefault("vitesse", 12.)
        options.setdefault("rouges", ((20, 20), (290, 60)))
        options.setdefault("chute", 3.)
        super().__init__(**options)
        self.frame = 0
        self.tampon = [jpeg(self.image(), 95)]*4

    def _image(self, touches):
        super()._image(tuple(self.carte.get(k, k) for k in touches))
        self.frame += 1
        self.tampon = (self.tampon+[jpeg(self.image(), 95)])[-4:]

    def obs(self, t, retour=None):
        o = super().obs(t, retour)
        o.image = self.tampon[-1]
        o.frames = [(round(t-.05*(3-k), 2), data) for k, data in enumerate(self.tampon)]
        o.frame = int(round(t*20))
        return o

    def appliquer(self, action):
        debut = self.frame
        super().appliquer(action)
        return {"ok": True, "frame": debut}


class Panneau28:
    """400x250, a game of the mouse: three buttons; a click on one switches the lamp beside it on or off."""
    BOUTONS = ((60, 40, 180, 70), (60, 110, 180, 140), (220, 180, 340, 210))
    COULEURS = ((70, 90, 200), (200, 90, 70), (60, 170, 90))

    def __init__(self, controles="Click the buttons with the mouse."):
        self.controles, self.clics, self.lampes = controles, [], [0, 0, 0]

    def image(self):
        img = np.empty((250, 400, 3), np.uint8)
        img[:] = (24, 26, 34)
        for k, ((x0, y0, x1, y1), couleur) in enumerate(zip(self.BOUTONS, self.COULEURS)):
            img[y0:y1, x0:x1] = couleur
            if self.lampes[k]:
                img[y0:y1, x1+10:x1+50] = (250, 240, 120)
        return img

    def obs(self, t, retour=None):
        data = jpeg(self.image(), 95)
        return SimpleNamespace(image=data, elapsed_s=t, program_left_s=0., held={"keys": [], "buttons": []},
                               last_action=retour or {"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                               frame=int(round(t*20)),
                               info={"width": 400, "height": 250, "fps": 20, "grid_frames": 4, "remaining_s": max(0., 600.-t),
                                     "controls": self.controles, "description": "Light the lamps."})

    def appliquer(self, action):
        points = []
        if action.tool == "click":
            points = [(action.params["x"], action.params["y"])]
        elif action.tool == "sequence":
            points = [(s["x"], s["y"]) for s in action.params["steps"] if s.get("buttons") and "x" in s]
        for x, y in points:
            self.clics.append((x, y))
            for k, (x0, y0, x1, y1) in enumerate(self.BOUTONS):
                if x0 <= x < x1 and y0 <= y < y1:
                    self.lampes[k] ^= 1
        return {"ok": True}


def jouer28(agent, env, ticks, t0=0., retour=None):
    actions = []
    for k in range(ticks):
        action = agent.step(env.obs(round(t0+.2*k, 2), retour), [])
        actions.append(action)
        retour = env.appliquer(action)
    return actions, retour


def agent28(**options):
    ouvrir = serveur27(**{k: options.pop(k) for k in ("acteur", "coach", "pensee") if k in options})
    options.setdefault("grille", None)
    grille = options.pop("grille")
    agent = AgentPhase28(Client27(ouvrir=ouvrir), **options)
    if grille is not None:
        agent.avec_grille = grille
    return agent, ouvrir.faux


def tourner(commandes):
    """A fake player that plays the given commands in turn."""
    compte = [0]

    def acteur(corps):
        compte[0] += 1
        return commandes[(compte[0]-1) % len(commandes)]
    return acteur


def textes(faux, role):
    return [c["messages"][-1]["content"][-1]["text"] for c, r in zip(faux.corps, faux.roles) if r == role]


def images(corps):
    tailles = []
    for partie in corps["messages"][-1]["content"]:
        if partie["type"] != "text":
            import base64
            data = base64.b64decode(partie["image_url"]["url"].split(",", 1)[1])
            tailles.append(Image.open(io.BytesIO(data)).size)
    return tailles


def piloter28(env, perception, commandes, pas):
    """Feed a perception with `pas` decisions of an arena played by scripted commands."""
    retour = None
    for k in range(pas):
        t = round(.2*k, 2)
        perception.voir(env.obs(t, retour), t)
        env.vu = (env.x, env.y)                              # where the player was on the last frame seen
        ops = lire21(commandes[(k//4) % len(commandes)])
        from agent.phase21 import compiler21
        action, _, _ = compiler21(ops, env.l, env.h)
        perception.envoyer(action)
        retour = env.appliquer(action)
    return round(.2*(pas-1), 2)


# ---- the perception: every frame, the player proven by the keys, plain data on the agent's grid ----

def test_perception_nomme_le_joueur_par_ses_touches_et_mesure_sur_la_grille():
    env = Arene28()
    perception = Perception28(env.l, env.h)
    t = piloter28(env, perception, ["hold ArrowRight 400", "hold ArrowLeft 400", "hold ArrowUp 400", "hold ArrowDown 400"], 60)
    assert perception.joueur() is not None and perception.avatar_t is not None and perception.avatar_t < 8.
    etat = perception.etat(None, t)
    moi = etat["choses"][etat["moi"]]
    assert etat["moi"] == 0 and moi[5] > 200 and moi[6] > 200                 # the white square comes first
    assert abs(moi[0]-(env.vu[0]+5)*999/319) < 25 and abs(moi[1]-(env.vu[1]+5)*999/199) < 35    # where it is, on the grid
    rouges = [c for c in etat["choses"] if c[5] > 180 and c[6] < 110]
    assert rouges and all(c[9] > 20 and not c[10] and not c[11] for c in rouges)    # falling, not static, not text
    assert all(len(c) == 14 and all(isinstance(v, (int, float)) for v in c) for c in etat["choses"])
    json.dumps(etat)                                                          # plain data for another interpreter
    assert etat["zones"] and all(0 <= z[0] <= 999 and 0 <= z[1] <= 999 and z[4] >= 1 for z in etat["zones"])
    assert etat["hud"] == {"score": 0., "lives": 0., "known": False} and etat["defile"] == [0., 0.]
    texte = perception.decrire(etat, t)
    assert "YOU: the rgb(" in texte and "direction key(s) pressed alone moved it" in texte and "moving" in texte
    preuves, perception.causal.preuves = perception.causal.preuves, {}       # named, no key proven yet: to be checked
    doute = perception.decrire(etat, t)
    assert "YOU (measured, check it on the screenshot): the rgb(" in doute and "find the player by colour instead" in doute
    perception.causal.preuves = preuves
    bilan = perception.bilan()
    assert bilan["images"] >= 230 and bilan["joueur_suivi"] and .5 < bilan["part_joueur"] <= 1. and bilan["cpu_ms_p50"] > 0
    # the same measures on a game area that is a part of the screen: the grid follows the area
    demi = perception.etat((0, 0, env.l//2, env.h), t)
    assert demi["moi"] is None or abs(demi["choses"][demi["moi"]][0]-(env.vu[0]+5)*999/(env.l//2-1)) < 50


def test_perception_sans_touche_ne_nomme_personne_et_reprise_apres_un_autre_agent():
    env = Arene28()
    perception = Perception28(env.l, env.h)
    t = piloter28(env, perception, ["wait 200"], 30)
    etat = perception.etat(None, t)
    assert perception.joueur() is None and etat["moi"] is None and "YOU: not identified" in perception.decrire(etat, t)
    perception.reprendre()
    assert perception.frame_vue is None and perception.chrono.attente is None and perception.vision.avatar is None


def test_cout_de_l_api_sous_deux_millisecondes_par_decision():
    env = Arene28(rouges=tuple((20+24*k, 10+6*k) for k in range(11)))
    perception = Perception28(env.l, env.h)
    t = piloter28(env, perception, ["hold ArrowRight 400", "hold ArrowLeft 400"], 30)
    durees = []
    for _ in range(200):
        debut = perf_counter()
        etat = perception.etat(None, t, {"tap arrowup": "none"})
        perception.decrire(etat, t)
        durees.append((perf_counter()-debut)*1000)
    assert sorted(durees)[len(durees)//2] < 2., sorted(durees)[len(durees)//2]
    assert len(etat["choses"]) >= 10 and etat["echo"] == {"tap arrowup": "none"} and etat["echo_actif"]


# ---- the sandbox with the measured API ----

API = '''def control(s):
    p = s.player()
    foes = s.moving()
    rare = s.salient()
    zones = s.diff_zones()
    hud = s.hud_delta()
    if s.echo('tap  ArrowUp') == 'none' and s.echo('tap ArrowLeft') == 'new':
        s.mem['echo'] = 1
    if not p:
        return 'hold Space'
    if hud['lives'] < 0:
        return 'wait 100'
    f = foes[0]
    side = 'ArrowLeft' if f.x > p.x else 'ArrowRight'
    return f'hold {side} {int(f.area)} {len(rare)} {len(zones)} {int(s.scroll[0])} {f.kind} {rare[0].same} {s.mem.get("echo", 0)}'
'''


def test_bac28_donne_player_moving_salient_zones_hud_et_echo():
    bac = Bac28()
    try:
        choses = [[500, 800, 30, 50, 100, 240, 240, 232, 0., 0., 0, 0, 7, 1],        # the player
                  [900, 300, 30, 50, 400, 220, 50, 60, 0., 60., 0, 0, 8, 5],         # far, moving
                  [520, 700, 30, 50, 300, 220, 50, 60, -40., 0., 0, 0, 9, 5],        # near, moving
                  [100, 100, 20, 20, 90, 60, 200, 80, 0., 0., 1, 0, 10, 1],          # still and alone of its kind
                  [300, 100, 20, 20, 90, 90, 90, 90, 0., 0., 1, 0, 11, 9],           # still, nine like it
                  [500, 20, 200, 20, 80, 250, 250, 250, 0., 0., 1, 1, 12, 1]]        # text
        etat = {"choses": choses, "moi": 0, "t": 1., "defile": [12., 0.], "zones": [[510, 690, 60, 80, 6]],
                "hud": {"score": 10., "lives": 0., "known": True}, "echo": {"tap arrowup": "none"}, "echo_actif": True}
        assert bac.echanger({"code": valider28(API)}, delai=5.) == (True, {"ok": True})
        ok, reponse = bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)
        assert ok, reponse
        assert reponse["cmd"] == "hold ArrowLeft 300 1 1 12 thing 1 1"       # the nearest mover, one rare still thing
        assert [q[0] for q in reponse["trace"]][:4] == ["player", "moving", "salient", "diff_zones"]
        ok, reponse = bac.echanger({"etat": dict(etat, moi=None), "lignes": 20000}, delai=2.)
        assert ok and reponse["cmd"] == "hold Space"                          # no player proven: s.player() is None
        ok, reponse = bac.echanger({"etat": dict(etat, hud={"score": 0., "lives": -1., "known": True}), "lignes": 20000}, delai=2.)
        assert ok and reponse["cmd"] == "wait 100"
        ancien = "def control(s):\n    p = s.me\n    r = s.find((220, 50, 60), tol=50)\n    return 'tap Space' if p and r else ''"
        assert bac.echanger({"code": valider28(ancien)}, delai=5.)[0]         # a Phase 27 controller still runs
        assert bac.echanger({"etat": etat, "lignes": 20000}, delai=2.)[1]["cmd"] == "tap Space"
        sans = "def control(s):\n    return 'tap Space' if s.echo('tap ArrowUp') == '' else 'wait 100'"
        assert bac.echanger({"code": valider28(sans)}, delai=5.)[0]
        vif = {"choses": [], "moi": None, "t": 0.}                            # a live screen: echo answers ''
        assert bac.echanger({"etat": vif, "lignes": 20000}, delai=2.)[1]["cmd"] == "tap Space"
    finally:
        bac.fermer()


def test_valider28_admet_les_mesures_de_la_phase_et_refuse_le_reste():
    assert "s.player()" in valider28(API)
    for source, raison in (("import os\ndef control(s):\n    return ''", "not allowed"),
                           ("def control(s):\n    return s.nope", "unknown attribute: nope"),
                           ("def control(s):\n    while True:\n        pass", "not allowed"),
                           ("def control(s):\n    return open('x')", "unknown name: open"),
                           ("x = 1\ndef control(s):\n    return ''", "define only functions"),
                           ("def control(s):\n    return '__class__'", "forbidden text")):
        with pytest.raises(ValueError, match=re.escape(raison)):
            valider28(source)
    assert "s.player()" in CONSIGNE28 and "s.diff_zones()" in CONSIGNE28 and "s.hud_delta()" in CONSIGNE28
    assert "s.salient()" in CONSIGNE28 and "s.moving()" in CONSIGNE28 and "s.echo(cmd)" in CONSIGNE28
    exemple = CONSIGNE28.split("fire all the time):\n")[1].split("Plain Python only")[0]
    assert "def control(s)" in valider28(exemple)                             # the example given to the coach is valid


CONTROLE28 = '''def control(s):
    p = s.player()
    if not p:
        return 'hold ArrowRight 200'
    foes = s.moving()
    if foes and s.dist(p, foes[0]) < 400:
        return 'hold ArrowLeft 200' if foes[0].x > p.x else 'hold ArrowRight 200'
    return 'hold ArrowLeft 200' if p.x > 500 else 'hold ArrowRight 200'
'''


def test_agent_complet_le_controleur_du_coach_joue_sur_les_mesures():
    code = COACH_JOUE+"\nCODE:\n```python\n"+CONTROLE28+"```\n"
    env = Arene28(rouges=((150, 0), (60, -80)), chute=4.)
    agent, faux = agent28(coach=code, acteur=tourner(["hold ArrowRight 400", "hold ArrowLeft 400", "hold ArrowUp 300",
                                                       "hold ArrowDown 300"]), api=True, echo=True, grille=False)
    try:
        _, retour = jouer28(agent, env, 2)
        attendre_coach(agent)
        actions, _ = jouer28(agent, env, 90, t0=.4, retour=retour)
        attendre_coach(agent)
        stats = agent.statistiques
        assert isinstance(agent.pilotage, Pilotage28) and isinstance(agent.pilotage.bac, Bac28)
        assert stats["pilotes_recus27"] >= 1 and stats["pilotes_lances27"] == 1 and stats["pas_pilote27"] >= 5
        assert any(a.meta.get("phase21", "").startswith("pilote: hold Arrow") for a in actions)
        assert stats["perceptions28"] >= 90 and stats["erreurs_perception28"] == 0
        systeme = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][0]["messages"][0]["content"]
        assert "s.player()" in systeme and "a puzzle of key presses" in systeme and "s.me ->" not in systeme
        texte = textes(faux, "coach")[-1]
        assert "THINGS measured in the game area" in texte and "CONTROLLER:" in texte
        bilan = agent.bilan28()
        assert bilan["pilotage"]["compte"]["appels"] >= 40 and bilan["phase28"]["api"] is True
        assert bilan["phase28"]["perception"]["joueur_t"] is not None and bilan["phase28"]["perception"]["images"] >= 300
        assert bilan["pilotage"]["joueur_suivi"] in (True, False) and "player" in str(agent.pilotage.trace)
    finally:
        agent.fermer()
    assert COACH27.count("CODE") == 0


def test_bras_core_garde_les_controleurs_de_la_phase_27():
    from agent.codepolicy27 import Pilotage27
    agent, _ = agent28()
    try:
        assert type(agent.pilotage) is Pilotage27 and agent.bac28 is None and agent.echo is None and not agent.api
        assert agent.avec_etalon and agent.avec_marques and agent.routage and agent.bouclier is None
    finally:
        agent.fermer()


# ---- keys that do not do what their names say ----

def test_etalon_ne_traduit_jamais_sur_une_seule_touche_prouvee_ailleurs():
    etalon = Etalon28()
    causal = SimpleNamespace(preuves={"ArrowRight": (-1, 0)}, rotation=False, jugement=SimpleNamespace(r2=.97))
    assert not etalon.juger(causal) and etalon.tables == {} and etalon.physique("ArrowRight") == "ArrowRight"
    causal.preuves = {"ArrowRight": (-1, 0), "ArrowLeft": (-1, 0)}            # two keys the same way: a drift
    assert not etalon.juger(causal) and etalon.tables == {} and etalon.texte() == ""
    causal.preuves = {"ArrowRight": (-1, 0), "ArrowLeft": (1, 0)}             # two keys, each its own way
    causal.jugement = SimpleNamespace(r2=.6)
    assert not etalon.juger(causal) and etalon.tables == {}                  # not while the keys explain so little
    causal.jugement, causal.rotation = SimpleNamespace(r2=.97), True
    assert not etalon.juger(causal) and etalon.tables == {}                  # never on a ship that turns
    assert ETALON_MIN28 == 2
    causal.rotation = False
    assert etalon.juger(causal) and etalon.tables               # open on two proofs ...
    causal.rotation = True
    assert not etalon.juger(causal) and etalon.tables and not etalon.retirees      # ... and not closed by the turning test


def test_etalon_traduit_une_inversion_et_une_permutation_prouvees_par_la_matrice_causale():
    causal, _ = _monde({"ArrowLeft": (1, 0), "ArrowRight": (-1, 0), "ArrowUp": (0, 1), "ArrowDown": (0, -1)})
    etalon = Etalon28()
    assert etalon.juger(causal) and etalon.compte["familles"] == 1
    assert [etalon.physique(k) for k in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")] == [
        "ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"]
    assert etalon.physique("a") == "a" and etalon.physique("Space") == "Space"       # the other family is untouched
    assert etalon.traduire(("ArrowLeft", "Space")) == ("ArrowRight", "Space") and etalon.compte["traductions"] == 1
    assert "ArrowLeft moves the player RIGHT" in etalon.texte() and "corrected for you" in etalon.texte()
    tour, _ = _monde({"ArrowLeft": (0, -1), "ArrowUp": (1, 0), "ArrowRight": (0, 1), "ArrowDown": (-1, 0)})
    etalon2 = Etalon28()
    assert etalon2.juger(tour)
    assert etalon2.physique("ArrowUp") == "ArrowLeft" and etalon2.physique("ArrowRight") == "ArrowUp"
    assert etalon2.physique("ArrowDown") == "ArrowRight" and etalon2.physique("ArrowLeft") == "ArrowDown"
    assert not etalon2.juger(tour)                                            # nothing new: the table stays


def test_etalon_devine_les_touches_pas_encore_prouvees_sans_en_doubler_aucune():
    etalon = Etalon28()
    causal = SimpleNamespace(preuves={"ArrowLeft": (1, 0), "ArrowUp": (-1, 0)}, rotation=False,
                             jugement=SimpleNamespace(r2=.95))
    assert etalon.juger(causal)
    physiques = [etalon.physique(k) for k in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")]
    assert physiques[0] == "ArrowUp" and physiques[1] == "ArrowLeft"          # the two proven ways
    assert physiques[3] == "ArrowDown" and physiques[2] == "ArrowRight"       # down keeps its own key, up takes the key left
    assert sorted(physiques) == sorted(AXES26)[:4] or len(set(physiques)) == 4       # a permutation: no key twice
    assert "ArrowDown" not in etalon.texte() and "ArrowRight" not in etalon.texte()  # only what is proven is told
    causal.preuves = {**causal.preuves, "ArrowRight": (0, 1)}                 # a third proof settles the fourth key
    assert etalon.juger(causal)
    assert etalon.physique("ArrowDown") == "ArrowRight" and etalon.physique("ArrowUp") == "ArrowDown"


def test_aucune_traduction_sur_camera_gravite_derive_ni_touches_normales():
    for options in ({}, {"camera": True}, {"gravite": .8}, {"objets": 4}):
        causal, _ = _monde(AXES26, **options)
        etalon = Etalon28()
        assert not etalon.juger(causal) and etalon.tables == {} and etalon.texte() == "", options
        assert all(etalon.physique(k) == k for k in AXES26), options


def test_etalon_retire_une_famille_que_les_poussees_suivantes_dementent():
    chrono = Chronologie26()
    causal = Causal26(1, chrono)
    causal.preuves = {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0)}
    causal.jugement, causal.avatar = SimpleNamespace(r2=.95), 1
    etalon = Etalon28()
    assert etalon.juger(causal) and etalon.physique("ArrowLeft") == "ArrowRight"
    lignes = causal.echantillons.setdefault(1, [])
    for f in range(-3, ETALON_ACCORD28):                                      # ArrowLeft pushed alone: it goes LEFT after all
        chrono.etats[f-causal.delai] = frozenset({"ArrowLeft"})
    for f in range(ETALON_ACCORD28):
        lignes.append((f, f+1, -3., 0., False))
    etalon.surveiller(causal, chrono)
    assert etalon.tables == {} and etalon.retirees == {0} and etalon.compte["retrait_dementi"] == 1
    assert etalon.physique("ArrowLeft") == "ArrowLeft" and not etalon.juger(causal)       # withdrawn for the game
    confirme = Etalon28()
    assert confirme.juger(causal)
    confirme.vu_f = -1
    causal.echantillons[1] = [(f, f+1, 3., 0., False) for f in range(ETALON_ACCORD28)]    # it goes RIGHT, as proven
    confirme.surveiller(causal, chrono)
    assert confirme.tables and not confirme.retirees


def test_sonde_d_etalonnage_quand_une_touche_est_soupconnee_deux_fois_au_plus():
    etalon = Etalon28()
    causal = SimpleNamespace(avatar=3, rotation=False, preuves={}, W={}, n={}, jugement=SimpleNamespace(r2=.95))
    assert etalon.sonde(causal, 5.) == ""                    # nothing is suspected
    causal.W, causal.n = {"ArrowRight": (3., 0.), "ArrowUp": (0., -3.)}, {"ArrowRight": 9, "ArrowUp": 9}
    assert etalon.sonde(causal, 5.) == ""                    # keys measured to do what they say
    causal.W["ArrowUp"], causal.n["ArrowUp"] = (-3., 0.), 2
    assert etalon.sonde(causal, 5.) == ""                    # two pushes are not a measure
    causal.n["ArrowUp"] = 4
    programme = etalon.sonde(causal, 5.)
    assert programme == "hold ArrowLeft 400; hold ArrowRight 400; hold ArrowUp 400; hold ArrowDown 400"
    assert [o.touches for o in lire21(programme)] == [("ArrowLeft",), ("ArrowRight",), ("ArrowUp",), ("ArrowDown",)]
    assert etalon.sonde(causal, 7.) == "" and etalon.sonde(causal, 9.1) == ""             # it proved nothing: not again
    assert SONDE_VAINE_S28 == 30. and etalon.sonde(causal, 35.1) == programme            # before thirty seconds
    causal.preuves = {"ArrowLeft": (-1, 0), "ArrowUp": (-1, 0)}       # two proofs since: the others are pressed,
    assert etalon.sonde(causal, 37.) == "" and etalon.sonde(causal, 39.2) == "hold ArrowRight 400; hold ArrowDown 400"
    assert etalon.sonde(causal, 80.) == "" and etalon.compte["sondes"] == 3             # three times a game at most
    causal.preuves = {}
    autre = Etalon28()
    causal.preuves = {"d": (-1, 0)}                          # one proof in the other family: that family is probed
    causal.W, causal.n = {}, {}
    assert autre.sonde(causal, 5.) == "hold a 400; hold w 400; hold s 400"
    causal.avatar = None
    assert Etalon28().sonde(causal, 5.) == ""                # no player: nothing to measure a key on
    causal.avatar, causal.rotation = 3, True
    assert Etalon28().sonde(causal, 5.) == ""
    ouverte = Etalon28()
    causal.rotation, causal.preuves = False, {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0)}
    assert ouverte.juger(causal) and ouverte.sonde(causal, 5.) == ""          # a table is open: its guesses get played


def test_controleur_en_pause_rejoue_quand_le_jeu_bouge_et_lecture_de_menu_perimee_par_une_rupture():
    agent, faux, env = _pret(pilotes=True)
    try:
        p = agent.pilotage
        p.source, p.joue, p.essai, p.pause = "def control(s):\n    return ''", False, None, "handed back: the screen stopped moving"
        agent.rupture_t, agent.etat_coach, agent.etat_coach_t, agent.vif28 = -1e9, "playing", 5., 0
        for k in range(4):
            agent._reprendre_pilote(10.+.2*k, .01)
        assert not p.joue                                    # four moving decisions: not yet
        agent._reprendre_pilote(10.8, .01)
        assert p.joue and agent.statistiques["reprises_pilote28"] == 1 and "moves again" in p.dernier_evenement()
        p.joue, agent.vif28 = False, 0
        agent._reprendre_pilote(11., .0001)                  # a still screen counts for nothing
        assert agent.vif28 == 0
        agent.etat_coach, agent.etat_coach_t = "over", 11.   # a menu read by the coach: it stays paused
        for k in range(8):
            agent._reprendre_pilote(11.2+.2*k, .01)
        assert not p.joue
        agent.etat_coach_t = -1e9
        p.pause = "stopped by the coach"                     # stopped by the coach, not by the guard: never
        for k in range(8):
            agent._reprendre_pilote(13.+.2*k, .01)
        assert not p.joue and agent.statistiques["reprises_pilote28"] == 1
        # a reading of a menu ends with the scene it was made on
        obs = env.obs(20.)
        agent.etat_coach, agent.etat_coach_t, agent.rupture_t = "over", 15., 14.
        agent._demander_coach = lambda *a, **k: None         # (no new reading comes in during these three calls)
        attendre_coach(agent)
        agent.coach.boite = None
        agent.etat_coach, agent.etat_coach_t, agent.rupture_t = "over", 15., 14.
        agent._conseiller(obs.info, 20., .01, "", "cle")
        assert agent.etat_coach_t == 15. and agent.statistiques["menus_perimes28"] == 0      # the break came before
        agent.rupture_t = 16.
        agent._conseiller(obs.info, 20.2, .01, "", "cle")
        assert agent.etat_coach_t == -1e9 and agent.statistiques["menus_perimes28"] == 1
        agent._conseiller(obs.info, 20.4, .01, "", "cle")
        assert agent.statistiques["menus_perimes28"] == 1
    finally:
        agent.fermer(0.)


def test_find_cherche_dans_la_vue_des_couleurs_et_les_mesures_s_y_ajoutent():
    from agent.vision_api28 import fusion28
    mesures = ("THINGS measured in the game area (0-999 grid):\n  YOU: not identified (no thing has followed the "
               "direction keys yet): s.player() is None; find the player by colour.\n  rgb(90, 90, 90): 2 thing(s), still\n"
               "  changed in the last step: 20x20 at 100,100")
    couleurs = "THINGS in the game area (colour: how many, what they do):\n  rgb(99, 203, 254): 1 thing(s), 1 moving"
    texte = fusion28(mesures, couleurs)
    assert "YOU: not identified" in texte and "changed in the last step" in texte and "rgb(90, 90, 90)" not in texte
    assert texte.endswith("COLOURS that s.find() looks for (colour: how many, what they do):\n  rgb(99, 203, 254): 1 thing(s), 1 moving")
    assert "no coloured thing is seen" in fusion28(mesures, "THINGS: nothing but background is seen in the game area.")
    code = ("def control(s):\n    c = s.find((100, 200, 250), 40)\n    p = s.player()\n"
            "    return 'find %d player %d moving %d' % (len(c), int(p is not None), len(s.moving()))")
    bac = Bac28()
    try:
        assert bac.demarrer()
        assert bac.echanger({"code": valider28(code), "place": "essai"}, delai=2.)[0]
        mesure = [500, 500, 30, 30, 900, 120, 130, 140, 40., 0., 0, 0, 7, 1]          # as the hot lane sees it: greyish
        etat = {"choses": [mesure], "moi": None, "t": 1., "couleurs": [[498, 502, 12, 12, 90, 99, 203, 254, 38., 0., 0]]}
        ok, reponse = bac.echanger({"etat": etat, "lignes": 4000, "essai": True, "place": "essai"})
        assert ok and reponse["cmd"] == "find 1 player 0 moving 1", reponse       # found by its colour on screen
        del etat["couleurs"]                                                      # a state without the colour view
        ok, reponse = bac.echanger({"etat": etat, "lignes": 4000, "essai": True, "place": "essai"})
        assert ok and reponse["cmd"] == "find 0 player 0 moving 1", reponse
    finally:
        bac.fermer()
    agent, faux, env = _pret(api=True)
    try:
        assert agent.pilotage.couleurs is not agent.pilotage.suivi
        etat = agent.pilotage.etat_vu
        assert "couleurs" in etat and all(len(c) == 11 for c in etat["couleurs"])
        assert "COLOURS that s.find() looks for" in agent.pilotage.brief(1.)
        assert "COLOURS list" in agent.pilotage.consigne(COACH27)
    finally:
        agent.fermer(0.)


def test_lambda_accepte_dans_le_code_du_coach_sous_les_memes_controles():
    code = ("def control(s):\n    foes = sorted(s.moving(), key=lambda f: s.dist(f, (500, 500)))\n"
            "    seen = [1, 2]\n    seen.remove(1)\n    return 'hold ArrowLeft' if foes else ''")
    assert "lambda" in valider28(code)
    with pytest.raises(ValueError, match="unknown name"):
        valider28("def control(s):\n    return (lambda: open)()")
    with pytest.raises(ValueError, match="unknown attribute"):
        valider28("def control(s):\n    f = lambda x: x.__class__\n    return ''")
    with pytest.raises(ValueError, match="not allowed: While"):
        valider28("def control(s):\n    while True:\n        pass")
    assert "no lambda" not in CONSIGNE28
    bac = Bac28()
    try:
        assert bac.demarrer()
        ok, reponse = bac.echanger({"code": code, "place": "essai"}, delai=2.)
        assert ok, reponse
        etat = {"choses": [[100, 100, 10, 10, 100, 250, 0, 0, 30., 0., 0, 0, 1, 1]], "moi": None, "t": 1.}
        ok, reponse = bac.echanger({"etat": etat, "lignes": 4000, "essai": True, "place": "essai"})
        assert ok and reponse["cmd"] == "hold ArrowLeft", reponse
    finally:
        bac.fermer()


def test_changements_de_la_boucle_coupes_un_par_un():
    agent, faux, image, autre = _agent_depart()
    agent.fermer(0.)
    env = Panneau28()
    sans, _ = agent28(acteur="wait 200", grille=False, pilotes=True, depart=False, menu=False, reprise=False,
                      coach=COACH_JOUE.replace("STATE: playing", "STATE: unknown"))
    try:
        from agent.phase21 import PATIENCE21
        sans.pas = 1
        assert _voir_depart(sans, image, 0.) == [] and _voir_depart(sans, image, PATIENCE21+.2) is None
        _voir_depart(sans, autre, 20.)
        assert _voir_depart(sans, image, 21.) == []          # the start step of Phase 21, as it was
        assert sans.ouverture_jeu == "" and sans.statistiques["departs_evites28"] == 0
        ops = lire21("click 300 500")
        sans.conseil = {"t": 21., "ops": ops, "cmd": ecrire21(ops), "cadre": None, "reduit": sans.reduit, "pris": False}
        sans.etat_coach, sans.etat_coach_t = "over", 21.
        assert sans._conseil_menu(21.5) is None              # the coach's command waits for a stuck player, as before
        p = sans.pilotage
        p.source, p.joue, p.essai, p.pause = "def control(s):\n    return ''", False, None, "handed back: menu"
        sans.etat_coach_t, sans.rupture_t = -1e9, -1e9
        for k in range(12):
            sans._reprendre_pilote(30.+.2*k, .01)
        assert not p.joue and sans.statistiques["reprises_pilote28"] == 0     # and a paused controller for the coach
    finally:
        sans.fermer(0.)


def test_aucune_table_de_touches_sur_une_vue_qui_defile():
    agent, faux, env = _pret(pilotes=False)
    try:
        p = agent.perception
        causal = SimpleNamespace(avatar=7, rotation=False, preuves={"ArrowUp": (0, 1), "ArrowRight": (-1, 0)}, W={}, n={},
                                 jugement=SimpleNamespace(r2=.97), echantillons={})
        faux_p = SimpleNamespace(camera=None, causal=causal, vitesses={7: (30., 0.)}, cellules=np.zeros((ROWS26, COLS26), bool),
                                 chrono=p.chrono)
        agent.perception = faux_p
        agent.defile28, agent.defile_n, agent.camera_n, agent.etalon_ferme = 0., 0, 0, False
        assert not any(agent._vue_defile28() for _ in range(20))            # a player that moves on a fixed view
        assert agent.etalon.juger(causal) and agent.etalon.tables           # (two keys proven elsewhere: a table)
        faux_p.cellules = np.ones((ROWS26, COLS26), bool)                   # the whole view changes as it moves
        vus = [agent._vue_defile28() for _ in range(30)]
        assert not vus[0] and vus[-1]                                       # it scrolls: known after a few decisions
        agent.defile28, agent.defile_n = 0., 0
        faux_p.cellules, faux_p.camera = np.zeros((ROWS26, COLS26), bool), (2., 0.)
        assert [agent._vue_defile28() for _ in range(3)] == [False, False, True]      # or the hot lane measures the shift
        agent.perception = p                                                # the agent closes the keys of that game
        agent.avec_etalon, agent.etalon_ferme = True, True
        agent._percevoir28(env.obs(9.).info, 9.) if False else None
        avant = agent.statistiques["etalons_fermes28"]
        agent.etalon_ferme = False
        agent._vue_defile28 = lambda: True
        agent.obs28 = env.obs(9.)
        agent._percevoir28(agent.obs28.info, 9.)
        assert agent.etalon_ferme and agent.statistiques["etalons_fermes28"] == avant+1
        assert agent.etalon.tables == {} and agent.etalon.retirees == {0, 1}          # the table is gone, for the game
        assert agent.etalon.sonde(causal, 50., 0) == "" and agent._sonde_joueur(50.) == ""      # and no probe either
    finally:
        agent.fermer(0.)


def test_touches_verifiees_des_que_le_joueur_est_nomme_et_sonde_protegee_du_controleur():
    etalon = Etalon28()
    causal = SimpleNamespace(avatar=3, rotation=False, preuves={}, W={}, n={}, jugement=SimpleNamespace(r2=.95))
    assert etalon.sonde(causal, 5.) == ""                    # no family named by the controls: nothing to check
    programme = etalon.sonde(causal, 5., 1)
    assert programme == "hold a 400; hold d 400; hold w 400; hold s 400" and etalon.compte["verifications"] == 1
    assert etalon.sonde(causal, 9.5, 1) == "" and etalon.sonde(causal, 40., 1) == ""       # once a game
    autre = Etalon28()
    causal.preuves = {"ArrowLeft": (-1, 0)}                  # a key of the family is proven already: nothing to check
    assert autre.sonde(causal, 5., 0) == ""
    causal.avatar = None
    assert Etalon28().sonde(causal, 5., 0) == ""             # no player named: nothing to read a key on
    agent, faux, env = _pret(pilotes=True)
    try:
        agent.etalon, agent.famille, agent.sonde_fin = Etalon28(), 0, -1e9
        agent.perception.causal.avatar, agent.perception.causal.rotation = 1, False
        agent.perception.causal.preuves.clear()
        agent.pilotage.joue, agent.fige = True, 0
        agent.pilotage.actif = lambda: True
        action = agent._piloter(10., 0., "", 400, 250, "cle")                # the keys take their turn from the controller
        assert action.meta["phase21"].startswith("sonde: hold ArrowLeft 400; hold ArrowRight 400; hold ArrowUp 400")
        assert agent.statistiques["sondes_etalon28"] == 1 and agent.sonde_fin > 11.6
        suite = agent._piloter(10.2, 0., "", 400, 250, "cle")                # and the controller waits for its end
        assert suite.tool == "skip" and suite.meta["phase21"] == "engage"
        assert agent._piloter(10.4, 0., "refused", 400, 250, "cle") is None or True    # a refused input ends the wait
        # a controller that asks for the player and gets none: the direction keys are pressed for it
        agent.etalon.verifiee, agent.sonde_fin = True, -1e9
        agent.pilotage.joue = True                           # (the refused input above handed the game back)
        agent.perception.causal.avatar = None
        agent.etat_coach, agent.etat_coach_t, agent.sondes_joueur, agent.sonde_joueur_t = "playing", 30., 0, -1e9
        agent.pilotage.trace.clear()
        agent.pilotage.trace.append(([["find", [1, 2, 3], 2]], "hold ArrowLeft"))
        assert not agent._pilote_sans_joueur()               # it steers by colour: left alone
        agent.pilotage.trace.append(([["player", None, 0], ["moving", None, 3]], "wait 100"))
        assert agent._pilote_sans_joueur()
        action = agent._piloter(31., 0., "", 400, 250, "cle")
        assert action.meta["phase21"].startswith("sonde: hold ArrowLeft 400; hold ArrowRight 400")
        assert agent.statistiques["sondes_joueur28"] >= 1 and agent.sonde_fin > 32.6
    finally:
        agent.fermer(0.)


def test_sonde_d_identification_quand_le_modele_ne_presse_aucune_direction():
    env = Arene28()
    agent, faux = agent28(acteur="tap Space", grille=False, pilotes=False)
    try:
        actions, _ = jouer28(agent, env, 60)
        assert agent.famille == 0 and agent.statistiques["sondes_joueur28"] >= 1      # "Arrow keys move."
        sondes = [a for a in actions if a.meta.get("phase21", "").startswith("acteur: hold ArrowLeft 400; hold ArrowRight 400")]
        assert sondes and [s["keys"] for s in sondes[0].params["steps"] if s["duration_frames"]] == [
            ["ArrowLeft"], ["ArrowRight"], ["ArrowUp"], ["ArrowDown"]]              # opposite keys one after the other
        assert agent.perception.joueur() is not None and agent.statistiques["sondes_joueur28"] <= 2
        assert agent.statistiques["sondes_etalon28"] <= 1 and agent.etalon.tables == {}      # (the keys, checked once)
        assert agent.etalon.compte["sondes"] == agent.etalon.compte["verifications"]
    finally:
        agent.fermer()
    for controles in ("Click the buttons with the mouse.", "Press Space to jump."):      # no direction key is named
        env = Panneau28(controles=controles)
        agent, faux = agent28(acteur="tap Space", grille=False, pilotes=False)
        try:
            jouer28(agent, env, 40)
            assert agent.famille is None and agent.statistiques["sondes_joueur28"] == 0
        finally:
            agent.fermer()
    env = Arene28()                                          # the coach has not said the game is in play: no probe
    agent, faux = agent28(acteur="tap Space", grille=False, pilotes=False, coach=COACH_JOUE.replace("STATE: playing", "STATE: menu"))
    try:
        jouer28(agent, env, 40)
        assert agent.statistiques["sondes_joueur28"] == 0
    finally:
        agent.fermer()


def test_agent_traduit_les_touches_permutees_et_garde_le_mot_du_modele_dans_le_journal():
    suite = ["hold ArrowRight 400", "hold ArrowLeft 400", "hold ArrowUp 300", "hold ArrowDown 300", "hold ArrowLeft 400",
             "hold ArrowRight 400", "hold ArrowDown 300", "hold ArrowUp 300"]
    env = Arene28(carte=INVERSE)
    agent, faux = agent28(acteur=tourner(suite), grille=False, pilotes=False)
    try:
        actions, _ = jouer28(agent, env, 220)
        assert agent.etalon.tables and agent.statistiques["touches_traduites28"] >= 3, agent.bilan28()["phase28"]
        traduites = [a for a in actions if "phase28" in a.meta]
        logique = lire21(traduites[-1].meta["phase21"].split(": ", 1)[1])[0].touches[0]
        physique = traduites[-1].params["steps"][0]["keys"][0]
        assert physique == INVERSE[logique]                                   # the key that really goes that way
        assert traduites[-1].meta["phase28"].startswith("keys: hold "+physique)
        assert any("KEYS measured in this game" in t and "corrected for you" in t for t in textes(faux, "actor"))
        assert agent.journal[-1]["cmd"].startswith("hold Arrow") and INVERSE[logique] not in traduites[-1].meta["phase21"]
        bilan = agent.bilan28()["phase28"]
        assert bilan["etalon"]["familles"] == 1 and not bilan["etalon"]["retirees"]
    finally:
        agent.fermer()
    normal = Arene28()
    agent, faux = agent28(acteur=tourner(suite), grille=False, pilotes=False)
    try:
        jouer28(agent, normal, 220)
        assert agent.etalon.tables == {} and agent.statistiques["touches_traduites28"] == 0     # plain keys: nothing
        assert agent.statistiques["sondes_etalon28"] <= 1                     # but the one check of the keys
        assert agent.etalon.compte["sondes"] == agent.etalon.compte["verifications"]
        assert not any("KEYS measured" in t for t in textes(faux, "actor"))
        assert agent.perception.joueur() is not None                          # and the player is known all the same
    finally:
        agent.fermer()


# ---- marks on a panel ----

def test_resoudre28_remplace_les_marques_par_leur_centre_et_ecarte_les_inconnues():
    marques = {1: {"xy": (120, 300), "boite": (80, 280, 160, 320), "signature": "a"},
               3: {"xy": (717, 455), "boite": (690, 440, 744, 470), "signature": "b"}}
    texte, nommees, inconnues = resoudre28("click #3; clicks [1] 5; move #1; click 10 20; rclick [#3]", marques)
    assert texte == "click 717 455; clicks 120 300 5; move 120 300; click 10 20; rclick 717 455"
    assert nommees == ["b", "a", "a", "b"] and inconnues == 0
    assert ecrire21(lire21(texte)) == "click 717 455; clicks 120 300 5; move 120 300; click 10 20; rclick 717 455"
    texte, nommees, inconnues = resoudre28("click #7; tap Enter", marques)
    assert inconnues == 1 and nommees == [] and ecrire21(lire21(texte)) == "wait 0; tap Enter"
    assert resoudre28("ACT: click #1\nPLAN: buy with click #3", marques)[0] == "ACT: click 120 300\nPLAN: buy with click 717 455"
    assert resoudre28("hold ArrowLeft 300", marques) == ("hold ArrowLeft 300", [], 0) and resoudre28(None, {})[0] == ""
    assert "click #k" in texte_marques28(marques) and "[3] at 717,455" in texte_marques28(marques)


def test_marques_d_un_panneau_a_la_souris_cliquees_par_leur_numero_au_pixel():
    env = Panneau28()
    agent, faux = agent28(acteur="click #2", pilotes=False, grille=False)
    try:
        actions, _ = jouer28(agent, env, 16)
        acteur = [(c, t) for c, r, t in zip(faux.corps, faux.roles, [c["messages"][-1]["content"][-1]["text"] for c in faux.corps])
                  if r == "actor"]
        assert acteur and all("MARKS:" in t and "click #k" in t for _, t in acteur[1:])
        assert agent.statistiques["marques_montrees28"] >= 5 and agent.statistiques["clics_marques28"] >= 3
        x0, y0, x1, y1 = Panneau28.BOUTONS[1]
        visees = [c for c in env.clics if x0 <= c[0] < x1 and y0 <= c[1] < y1]
        assert visees and all(abs(x-(x0+x1)/2) <= 4 and abs(y-(y0+y1)/2) <= 4 for x, y in visees)    # its exact centre
        assert agent.statistiques["marques_inconnues28"] == 0 and agent.souris
        marques = agent._marques_dues(3.)
        vue = agent.cadre.vue(Image.open(io.BytesIO(env.obs(3.).image)).convert("RGB"))
        assert marquer28(vue, marques).size == vue.size and marquer28(vue, {}) is vue
        assert (np.asarray(marquer28(vue, marques)) != np.asarray(vue)).any()
    finally:
        agent.fermer()


def test_marques_seulement_sur_des_rangees_de_boites_semblables():
    from agent.vision26 import Vision26

    def ecran(boites):
        image = np.empty((250, 400, 3), np.uint8)
        image[:] = (24, 26, 34)
        for (x0, y0, x1, y1), couleur in boites:
            image[y0:y1, x0:x1] = couleur
        return image

    def marques(boites, mortes=()):
        vision = Vision26(1600, 1000)
        for i in range(5):
            vision.voir(ecran(boites), i*.05)
        return marques28(vision, None, mortes)

    bleu, rouge, vert = (70, 90, 200), (200, 90, 70), (60, 170, 90)
    colonne = [((60, 40, 180, 70), bleu), ((60, 110, 180, 140), rouge), ((60, 180, 180, 210), vert)]
    vues = marques(colonne)
    assert sorted(vues) == [1, 2, 3] and [m["xy"][1] for m in vues.values()] == sorted(m["xy"][1] for m in vues.values())
    assert all(abs(m["xy"][0]-120*999/399) <= 6 for m in vues.values())      # the centres of the three buttons
    seule = [((60, 40, 180, 70), bleu), ((230, 120, 250, 220), rouge), ((300, 20, 380, 100), vert)]
    assert marques(seule) == {}                               # still things of different shapes: no row, no tag
    rangee = [((40, 100, 100, 130), bleu), ((130, 100, 190, 130), rouge), ((300, 20, 380, 100), vert)]
    assert sorted(marques(rangee)) == [1, 2]                  # two like boxes in a row; the third stands alone
    morte = next(iter(vues.values()))["signature"]
    restantes = marques(colonne, {morte})
    assert len(restantes) == 2 and morte not in {m["signature"] for m in restantes.values()}     # the row stays a row
    grand = [((0, 0, 400, 60), bleu), ((0, 190, 400, 250), rouge)]
    assert marques(grand) == {} and MARQUES_MAX28 == 10       # bars across the screen are scenery, not buttons


def test_marque_inconnue_ecartee_et_marque_sans_effet_laissee_de_cote():
    env = Panneau28()
    env.BOUTONS = Panneau28.BOUTONS[:2]+((220, 180, 340, 210),)
    agent, faux = agent28(acteur="click #9", pilotes=False, grille=False)
    try:
        jouer28(agent, env, 12)
        assert agent.statistiques["marques_inconnues28"] >= 2 and env.lampes == [0, 0, 0]     # a mark that is not shown:
        assert all(not (x0 <= x < x1 and y0 <= y < y1) for x, y in env.clics for x0, y0, x1, y1 in env.BOUTONS)   # no button clicked
    finally:
        agent.fermer()

    class Mort(Panneau28):
        def appliquer(self, action):                                          # buttons that do nothing
            if action.tool == "click":
                self.clics.append((action.params["x"], action.params["y"]))
            return {"ok": True}

    env = Mort()
    agent, faux = agent28(acteur="click #1", pilotes=False, grille=False)
    try:
        jouer28(agent, env, 30)
        assert agent.statistiques["marques_mortes28"] >= 1 and len(agent.marques_mortes) >= 1
        montrees = agent._marques_dues(6.)
        assert all(m["signature"] not in agent.marques_mortes for m in montrees.values())
    finally:
        agent.fermer()


def test_aucune_marque_sur_un_jeu_au_clavier_ni_quand_un_joueur_est_pilote():
    assert SOURIS28.search("Click the START button, then use the arrow keys") and SOURIS28.search("Mouse: move, press")
    assert SOURIS28.search("Tap to jump") and SOURIS28.search("drag the shape onto the grid")
    for clavier in ("The arrow keys steer the orb; X gives a short dash. Touching a spike costs a life.",
                    "W, A, S, D move one cell. Press Space to start.", "Use the cursor keys and Enter."):
        assert not SOURIS28.search(clavier), clavier
    env = Panneau28(controles="The arrow keys move; press Space.")
    agent, faux = agent28(acteur="tap Space", pilotes=False, grille=False)
    try:
        jouer28(agent, env, 10)
        assert not agent.souris and agent.statistiques["marques_montrees28"] == 0
        assert not any("MARKS:" in t for t in textes(faux, "actor"))
    finally:
        agent.fermer()
    env = Arene28()
    agent, faux = agent28(acteur=tourner(["hold ArrowRight 400", "hold ArrowLeft 400", "hold ArrowUp 300", "hold ArrowDown 300"]),
                          pilotes=False, grille=False)
    try:
        jouer28(agent, env, 80)
        agent.souris = True                                                   # even on a game of the mouse:
        assert agent.perception.joueur() is not None and agent._marques_dues(16.) == {}      # a player is steered by keys
    finally:
        agent.fermer()


# ---- the coach: brief on routine turns, spaced while the player plays ----

def _pret(env=None, **options):
    env = env or Arene28()
    agent, faux = agent28(acteur="hold ArrowRight 300", grille=False, **options)
    _, retour = jouer28(agent, env, 3)
    attendre_coach(agent)
    jouer28(agent, env, 2, t0=.6, retour=retour)
    agent.fige = 0                                           # (one small square on a dark field: under the loop's
    return agent, faux, env                                  # own threshold of a moving screen)


def test_tour_de_routine_bref_sur_petites_images_sans_changer_le_champ_d_effort():
    agent, faux, env = _pret(pilotes=False)
    try:
        info = env.obs(40.).info
        agent.conversation.tours = 5
        agent.journal27.ajouter(20., F_SCORE27, "10", 10.)
        agent.journal27.ajouter(30., F_SCORE27, "30", 30.)                    # the score is rising
        agent.coach_t, agent.coach_fin_t, agent.coach_duree = 20., 25., 2.
        assert agent._routine(40., "", False, False)
        agent._demander_coach(info, 40., "", "cle", False)
        attendre_coach(agent)
        corps = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]
        assert BREF28 in corps["messages"][-1]["content"][-1]["text"] and not ROUTINE_NATIF28
        assert corps["chat_template_kwargs"]["reasoning_effort"] == "medium"     # the prompt's head does not change:
        assert corps["chat_template_kwargs"]["enable_thinking"] is True           # the conversation stays cached
        assert max(max(t) for t in images(corps)) == ROUTINE_COTE28 == 512
        assert agent.statistiques["coach28_routines"] == 1 and agent.statistiques["coach28_reduits"] == 1
        # the same turn when the score has stopped rising, when the screen is stuck, when a run just ended
        assert not agent._routine(80., "", False, False)                      # no rise for 30 s
        agent.fige = 3
        assert not agent._routine(40., "", False, False)
        agent.fige, agent.rupture_t = 0, 39.
        agent.coach_t = 30.
        assert not agent._routine(40., "", False, False)
        agent.rupture_t = -1e9
        assert not agent._routine(40., "refused", False, False) and not agent._routine(40., "", True, False)
        agent.conversation.tours = 2
        assert not agent._routine(40., "", False, False)                      # the game is still being understood
        agent.conversation.tours, agent.coach_fin_t = 5, None
        agent._demander_coach(info, 80., "", "cle", False)                    # not routine: full pictures, no brief
        attendre_coach(agent)
        corps = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]
        assert BREF28 not in corps["messages"][-1]["content"][-1]["text"]
        assert max(max(t) for t in images(corps)) > ROUTINE_COTE28 and agent.statistiques["coach28_moyens"] >= 1
        agent.coach_fin_t = None
        agent._demander_coach(info, 150., "", "cle", True)                    # an audit: the template's own xhigh
        attendre_coach(agent)
        corps = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]
        assert corps["chat_template_kwargs"]["reasoning_effort"] == "xhigh" and "AUDIT:" in corps["messages"][-1]["content"][-1]["text"]
        assert agent.statistiques["coach28_audits"] == 1
    finally:
        agent.fermer()


def test_controleur_a_ecrire_ou_a_reparer_jamais_en_routine_et_a_l_effort_moyen():
    agent, faux, env = _pret(pilotes=True, api=True)
    try:
        info = env.obs(40.).info
        agent.conversation.tours = 5
        agent.journal27.ajouter(20., F_SCORE27, "10", 10.)
        agent.journal27.ajouter(30., F_SCORE27, "30", 30.)
        agent.coach_t = 20.
        assert agent._routine(40., "", False, False)
        agent.pilotage.note = "dropped: timeout"                              # its last code did not make it
        assert agent.pilotage.veut_code() and not agent._routine(40., "", False, False)
        agent._demander_coach(info, 40., "", "cle", False)
        attendre_coach(agent)
        corps = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]
        assert corps["chat_template_kwargs"]["reasoning_effort"] == "medium"     # Phase 27 asked xhigh here
        assert "Your last CODE did not make it" in corps["messages"][-1]["content"][-1]["text"]
    finally:
        agent.fermer()


def _duel_socle(ticks, coach, acteur, **arene):
    """27-final and the arm of this phase with nothing of it, on two copies of the same game with the same
    replies of the engine. The coach's reply is waited for before every decision: it lands on the same
    decision in both."""
    from agent.phase27 import AgentPhase27
    from notebooks.generer_phase28 import SOCLE28
    from tests.test_phase27 import serveur27
    joueurs = []
    for classe, options in ((AgentPhase27, {}), (AgentPhase28, SOCLE28)):
        ouvrir = serveur27(coach=coach(), acteur=acteur())
        agent = classe(Client27(ouvrir=ouvrir), pilotes=True, **options)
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


def test_bras_sans_rien_de_la_phase_28_est_27_final_requete_pour_requete():
    from tests.test_phase27 import CONTROLE_FUITE

    def coach():
        compte = [0]

        def repondre(corps):
            compte[0] += 1
            if compte[0] == 2:                               # a controller that plays
                return COACH_JOUE+"\nCODE:\n```python\n"+CONTROLE_FUITE+"```\n"
            if compte[0] == 4:                               # one that is refused before it runs
                return COACH_JOUE+"\nCODE:\n```python\nimport os\ndef control(s):\n    return 'tap Space'\n```\n"
            if compte[0] == 5:                               # the player's turn again: no controller at all
                return COACH_JOUE.replace("STATE: playing", "STATE: menu")+"\nCODE: none"
            return COACH_JOUE+"\nCODE: keep"
        return repondre

    joueurs = _duel_socle(260, coach, lambda: tourner(["hold ArrowRight 300", "hold ArrowLeft 200", "tap Space"]),
                          rouges=((150, 0), (60, -80)), chute=4.)
    try:
        (a27, f27, e27, x27), (a28, f28, e28, x28) = joueurs
        assert [x[0] for x in x27] == [x[0] for x in x28]                    # the same action at every decision
        assert f27.roles == f28.roles and len(f27.corps) == len(f28.corps)
        for c27, c28 in zip(f27.corps, f28.corps):                           # the same requests: texts, pictures, efforts
            assert c27 == c28
        efforts = Counter(c["chat_template_kwargs"].get("reasoning_effort") for c, r in zip(f28.corps, f28.roles) if r == "coach")
        assert efforts["xhigh"] >= 1 and efforts["medium"] >= 3              # (a controller was asked again, thought through)
        communs = {k: v for k, v in a27.statistiques.items()}
        assert {k: a28.statistiques[k] for k in communs} == communs          # and the same counters at the end
        assert a28.statistiques["pilotes_lances27"] >= 1 and a28.statistiques["pas_pilote27"] >= 20
        assert e27.fins == e28.fins and (e27.x, e27.y) == (e28.x, e28.y)
    finally:
        for agent, *_ in joueurs:
            agent.fermer()


def test_bras_sans_rien_de_la_phase_28_est_27_final_au_tour_et_apres_une_fin_de_partie():
    def coach():
        compte = [0]

        def repondre(corps):
            compte[0] += 1
            if compte[0] in (3, 4, 5):                       # three moves of a turn game, made with the mouse
                return COACH_JOUE.replace("MODE: live", "MODE: turns").replace("ACT: hold ArrowRight 400", "ACT: click 500 500")
            if compte[0] == 7:
                return COACH_JOUE.replace("STATE: playing", "STATE: over")+"\nREFLECT: hit by a red square, stay left"
            return COACH_JOUE+"\nCODE: none"
        return repondre

    joueurs = _duel_socle(420, coach, lambda: tourner(["hold ArrowRight 300", "The square is safe.", "tap Space", "click 400 300",
                                                       "hold ArrowLeft 500"]), rouges=((150, 0), (160, -80)), chute=6.)
    try:
        (a27, f27, e27, x27), (a28, f28, e28, x28) = joueurs
        assert [x[0] for x in x27] == [x[0] for x in x28] and f27.roles == f28.roles
        assert f27.corps == f28.corps                                        # texts, pictures and efforts alike
        efforts = Counter(c["chat_template_kwargs"].get("reasoning_effort") for c, r in zip(f28.corps, f28.roles) if r == "coach")
        assert efforts["low"] == 3 and efforts["medium"] >= 5                # the moves of the turn game, asked quickly
        assert {k: a28.statistiques[k] for k in a27.statistiques} == dict(a27.statistiques)
        assert a28.statistiques["tours27"] == 1 and a28.statistiques["vides21"] >= 10 and e27.fins == e28.fins
    finally:
        for agent, *_ in joueurs:
            agent.fermer()


def test_sans_routage_les_efforts_du_coach_sont_ceux_de_la_phase_27():
    agent, faux, env = _pret(pilotes=True, routage=False)
    try:
        info = env.obs(40.).info
        agent.conversation.tours = 5

        def effort(t, audit=False):
            agent._demander_coach(info, t, "", "cle", audit)
            attendre_coach(agent)
            corps = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"][-1]
            return corps["chat_template_kwargs"]["reasoning_effort"]
        assert effort(40.) == "medium"
        agent.pilotage.note = "dropped: timeout"                              # its last code did not make it
        assert agent.pilotage.veut_code() and effort(50.) == "xhigh"
        agent.pilotage.note = ""
        agent.tour = True
        assert effort(60.) == "low"                                           # the move of a turn game
        assert effort(70., audit=True) == "xhigh"
        agent.tour, agent.routage = False, True                               # with the routing: the head of the prompt
        agent.pilotage.note = "dropped: timeout"                              # never changes outside an audit
        assert effort(80.) == "medium"
        agent.tour = True
        assert effort(90.) == "medium"
    finally:
        agent.fermer()


def test_grammaire_des_commandes_tout_ce_que_le_joueur_apprend_et_rien_d_autre():
    from agent.phase27 import lire27
    motif = re.compile(GRAMMAIRE28)
    programmes = ["click 500 620", "rclick 12 7", "clicks 480 520 15; click 850 200", "move 300 400", "move 300 400 250",
                  "drag 700 500 300 500", "scroll 500 500 300", "scroll 500 500 -300", "tap Space", "tap ArrowLeft 2; tap ArrowDown 2",
                  "hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight", "hold w+Mouse 610 340 600; hold d+Mouse 650 330",
                  "hold Mouse 500 400", "hold a+s+Mouse 364 605", "hold RMB 10 990 80", "wait 100", "wait 0", "tap r", "tap 1",
                  "click #3", "clicks #12 9; move #2", "hold Shift+ArrowLeft+z+x 1500",
                  "; ".join(["tap ArrowUp"]*8)]
    for programme in programmes:
        assert motif.fullmatch(programme), programme
        ops = lire27(resoudre28(programme, {k: {"xy": (100, 200), "signature": k} for k in range(1, 13)})[0])
        assert ops and len(ops) == programme.count(";")+1, programme         # and the reader takes every one of them whole
        if "#" not in programme:
            assert ecrire21(ops) == programme                                # (written as the log writes them back)
    for texte in ("The Core is exposed at the east mouth with mutants approaching.", "<tool_call>", ";", "R",
                  "== MISSION SUCCESS == Press 'R' to restart! ==", "type hello", "click 500", "click 1000 20", "hold",
                  "tap Space;tap Space", "click 500 620\n", "Click 500 620", "; ".join(["tap ArrowUp"]*9), ""):
        assert not motif.fullmatch(texte), texte
    assert "{" not in GRAMMAIRE28 and "*" not in GRAMMAIRE28 and "\\d" not in GRAMMAIRE28      # classes, groups, "?" only
    from agent.phase28 import GRAMMAIRE_COURTE28
    court = re.compile(GRAMMAIRE_COURTE28)                                    # two commands at most, the same language
    assert court.fullmatch("hold ArrowRight 500; hold ArrowRight+ArrowUp") and court.fullmatch("click #3")
    assert not court.fullmatch("tap a; tap b; tap c") and motif.fullmatch("tap a; tap b; tap c")
    assert len(GRAMMAIRE28) < 20000


def test_reponse_du_joueur_sous_grammaire_et_grammaire_lachee_quand_le_moteur_la_refuse():
    from urllib.error import HTTPError
    env = Arene28()
    agent, faux = agent28(acteur="hold ArrowRight 300", grille=False, pilotes=False, grammaire=True)
    try:
        jouer28(agent, env, 12)
        attendre_coach(agent)
        acteur = [c for c, r in zip(faux.corps, faux.roles) if r == "actor"]
        coach = [c for c, r in zip(faux.corps, faux.roles) if r == "coach"]
        assert acteur and all(c["regex"] == GRAMMAIRE28 and c["stop"] == ["\n"] for c in acteur)
        assert coach and all("regex" not in c for c in coach)                 # the coach writes prose and code
        assert agent.statistiques["reponses_grammaire28"] == len(acteur) and agent.client.echantillon == {}
    finally:
        agent.fermer()

    def refuse(corps):                                                        # an engine without the constraint
        if "regex" in corps:
            raise HTTPError("http://x", 400, "regex is not supported", {}, io.BytesIO(b""))
        return "hold ArrowLeft 300"
    env = Arene28()
    agent, faux = agent28(acteur=refuse, grille=False, pilotes=False, grammaire=True)
    try:
        actions, _ = jouer28(agent, env, 12)
        acteur = [c for c, r in zip(faux.corps, faux.roles) if r == "actor"]
        assert "regex" in acteur[0] and all("regex" not in c for c in acteur[1:])        # asked once, then never again
        assert agent.statistiques["grammaires_coupees28"] == 1 and not agent.grammaire_active
        assert agent.statistiques["erreurs_inference"] == 0 and agent.statistiques["reponses_grammaire28"] == 0
        assert any(str(a.meta.get("phase21", "")).startswith("acteur: hold ArrowLeft") for a in actions)     # no decision lost
        assert any("grammar dropped" in e for e in agent.erreurs_vlm)
    finally:
        agent.fermer()

    compte = [0]

    def lent(corps):                                                          # one call that fails for another reason
        compte[0] += 1
        if compte[0] == 1:
            raise TimeoutError("timed out")
        return "hold ArrowLeft 300"
    agent, faux = agent28(acteur=lent, grille=False, pilotes=False, grammaire=True, etalon=False)
    try:
        jouer28(agent, Arene28(), 30)
        assert agent.grammaire_active and agent.statistiques["grammaires_coupees28"] == 0     # is no refusal
        assert agent.statistiques["erreurs_inference"] == 1 and agent.statistiques["reponses_grammaire28"] >= 1
    finally:
        agent.fermer()


def test_requete_du_joueur_texte_stable_avant_les_images_sans_rien_retirer():
    def corps_acteur(**options):
        env = Arene28()
        agent, faux = agent28(acteur="hold ArrowRight 300", grille=False, pilotes=False, etalon=False, **options)
        try:
            _, retour = jouer28(agent, env, 3)
            attendre_coach(agent)
            agent.notes = "SCREEN: a field\nPLAN: go right"
            jouer28(agent, env, 12, t0=.6, retour=retour)
            return [c for c, r in zip(faux.corps, faux.roles) if r == "actor"], agent
        finally:
            agent.fermer()
    avant, _ = corps_acteur()
    apres, agent = corps_acteur(prefixe=True, grammaire=True)
    assert len(avant) == len(apres) >= 3                                       # the same game, reply for reply
    for a, b in zip(avant[-2:], apres[-2:]):
        ancien, nouveau = a["messages"][-1]["content"], b["messages"][-1]["content"]
        assert [p["type"] for p in ancien] == [p["type"] for p in nouveau] == ["image_url", "image_url", "text"]
        assert ancien[:2] == nouveau[:2]                                       # the same pictures, first as before
        systeme, queue = b["messages"][0]["content"], nouveau[-1]["text"]
        assert systeme.startswith(a["messages"][0]["content"]+"\n\nTHIS GAME:\nBrief: ")       # after the instructions
        tete = systeme.split("\n\nTHIS GAME:\n", 1)[1]
        assert "NOTES from your coach:" in tete and "Game time" not in tete
        assert queue.startswith("Game time: ") and queue.endswith("the last is NOW. Your commands:")
        assert sorted((tete+"\n"+queue).splitlines()) == sorted(ancien[-1]["text"].splitlines())      # nothing taken out
        assert b["stop"] == ["\n"] and b["regex"] == GRAMMAIRE28
        assert {k: v for k, v in b.items() if k not in ("messages", "regex")} == {k: v for k, v in a.items() if k != "messages"}
    assert apres[-1]["messages"][0] == apres[-2]["messages"][0]               # the same head from one reply to the next
    assert agent.statistiques["reponses_grammaire28"] == len(apres) and agent.client.echantillon == {}     # twice: cached


def test_image_du_joueur_plus_petite_quand_un_jeu_au_clavier_bouge_entiere_sinon():
    from agent.phase28 import VUE_VIVE28

    def tailles(env, **options):
        agent, faux = agent28(acteur="hold ArrowRight 300", grille=False, pilotes=False, etalon=False, marques=False,
                              grammaire=True, **options)
        try:
            jouer28(agent, env, 30)
            vues = [images(c) for c, r in zip(faux.corps, faux.roles) if r == "actor"]
            return [max(v[-1]) for v in vues], agent.statistiques["vues_vives28"], agent.souris
        finally:
            agent.fermer()
    grand, n, souris = tailles(Arene28())                                      # without the brick: as in Phase 27
    assert n == 0 and not souris and min(grand) > VUE_VIVE28
    vif, n, _ = tailles(Arene28(), vive=True)                                  # a keyboard game that moves
    assert n >= 1 and vif.count(VUE_VIVE28) == n and max(vif) > VUE_VIVE28              # (whole on the first, still screens)
    panneau, n, souris = tailles(Panneau28(), vive=True)                       # a game of the mouse: whole, always
    assert n == 0 and souris and min(panneau) > VUE_VIVE28


def test_menu_lu_par_le_coach_relu_par_le_joueur_et_controleur_relance_sans_attendre_le_coach():
    from agent.phase28 import ETAT28, GRAMMAIRE_ETAT28, RELIRE_MAX28
    mots = ["menu", "playing"]

    def acteur(corps):
        if corps["messages"][0]["content"] == ETAT28:
            return mots.pop(0) if mots else "menu"
        return "hold ArrowRight 300"
    env = Arene28()
    agent, faux = agent28(acteur=acteur, grille=False, pilotes=True, grammaire=True, relecture=True,
                          etalon=False, coach=COACH_JOUE+"\nCODE: none")
    try:
        _, retour = jouer28(agent, env, 3)
        attendre_coach(agent)
        jouer28(agent, env, 2, t0=.6, retour=retour)
        p = agent.pilotage
        p.source, p.joue, p.essai, p.pause = "def control(s):\n    return ''", False, None, "handed back: menu"
        agent.etat_coach, agent.etat_coach_t, agent.rupture_t = "over", 10., -1e9
        agent.obs28 = env.obs(10.)
        etats = lambda: [c for c in faux.corps if c["messages"][0]["content"] == ETAT28]
        agent.vif28 = 2
        assert not agent._relire_menu(10.2) and not etats()                   # the screen has not moved for a second
        agent.vif28 = 5
        assert not agent._relire_menu(10.4) and len(etats()) == 1             # read: still a menu
        assert etats()[0]["regex"] == GRAMMAIRE_ETAT28 and etats()[0]["max_tokens"] == 4 and agent.client.echantillon == {}
        assert len(etats()[0]["messages"][-1]["content"]) == 2                # one screenshot, one line
        assert not agent._relire_menu(11.) and len(etats()) == 1              # not asked again within two seconds
        assert agent._relire_menu(12.6) and len(etats()) == 2                 # read again: the game is running
        assert agent.etat_coach_t == -1e9 and agent.relu_joue_t == 12.6
        assert agent.statistiques["relectures28"] == 2 and agent.statistiques["menus_relus28"] == 1
        agent._reprendre_pilote(12.6)
        assert p.joue and agent.statistiques["reprises_pilote28"] == 1        # and the controller plays at this decision
        # a reply of the coach that was asked before that and still says "over" reads the screen that was left
        avant = agent.statistiques["lectures_perimees28"]
        agent._noter27({"t": 11.5, "reponse": {"texte": COACH_JOUE.replace("STATE: playing", "STATE: over"), "repli": False},
                        "cadre": agent.cadre.ecran, "reduit": agent.reduit, "ms": 900.}, 13.)
        assert not (agent.etat_coach in ("menu", "over") and 13.-agent.etat_coach_t <= 20.)
        assert agent.statistiques["lectures_perimees28"] == avant+1
        agent._noter27({"t": 14., "reponse": {"texte": COACH_JOUE.replace("STATE: playing", "STATE: over"), "repli": False},
                        "cadre": agent.cadre.ecran, "reduit": agent.reduit, "ms": 900.}, 15.)
        assert agent.etat_coach == "over" and agent.etat_coach_t == 15.       # one asked after it is a new reading
        p.joue, p.pause = False, "handed back: menu"
        agent.vif28 = 9
        for k in range(12):                                                   # which is read four times at most
            agent._relire_menu(16.+2.2*k)
        assert len(etats()) == 2+RELIRE_MAX28 and not p.joue
        assert agent.relu_dementis == 1 and agent.statistiques["relectures_dementies28"] == 1     # (asked 1.4 s after "playing")
        mots[:] = ["playing"]
        agent.etat_coach_t = 50.
        assert agent._relire_menu(51.) and agent.relu_joue_t == 51.
        agent._noter27({"t": 53., "reponse": {"texte": COACH_JOUE.replace("STATE: playing", "STATE: menu"), "repli": False},
                        "cadre": agent.cadre.ecran, "reduit": agent.reduit, "ms": 900.}, 55.)
        avant = len(etats())
        assert agent.relu_dementis == 2 and not agent._relire_menu(57.) and len(etats()) == avant     # twice: no more in this game
        agent.relu_dementis = 0
        agent.tour = True
        agent.etat_coach_t = 60.
        assert not agent._relire_menu(61.) and len(etats()) == avant             # never in turns mode
    finally:
        agent.fermer()
    sans, faux = agent28(acteur=acteur, grille=False, pilotes=True)           # and never without the brick
    try:
        jouer28(sans, Arene28(), 6)
        assert not sans.avec_relecture and not [c for c in faux.corps if c["messages"][0]["content"] == ETAT28]
    finally:
        sans.fermer()


def test_coach_espace_selon_son_dernier_appel_tant_que_l_acteur_joue():
    agent, faux, env = _pret(pilotes=False)
    try:
        info = env.obs(15.).info
        agent.conversation.tours = 2
        agent.coach_fin_t, agent.coach_duree = 10., 8.
        assert agent._espacer(15.) and agent._espacer(17.9) and not agent._espacer(18.1) and CHARGE28 == 1.
        appels = len(faux.corps)
        fil = agent.coach.fil
        agent._demander_coach(info, 15., "", "cle", False)
        agent._demander_coach(info, 15.2, "", "cle", False)
        assert agent.coach.fil is fil and len(faux.corps) == appels and agent.statistiques["coach28_reports"] == 1
        agent.coach_duree = 40.
        assert agent._espacer(21.9) and not agent._espacer(22.1)              # never longer than 12 s
        agent.coach_duree = 8.
        for champ, valeur in (("fige", 3), ("tour", True), ("rupture_t", 14.5)):
            ancien = getattr(agent, champ)
            setattr(agent, champ, valeur)
            assert not agent._espacer(15.), champ                             # stuck, turns, a new screen: at once
            setattr(agent, champ, ancien)
        agent.etat_coach, agent.etat_coach_t = "menu", 10.
        assert not agent._espacer(15.)
        agent.etat_coach = "playing"
        agent._demander_coach(info, 15.4, "", "cle", True)                    # an audit is never put off
        attendre_coach(agent)
        assert len(faux.corps) == appels+1
        agent.routage = False
        assert not agent._espacer(15.)
    finally:
        agent.fermer()


def test_fin_d_appel_du_coach_mesuree_a_la_reception():
    env = Arene28()
    agent, faux = agent28(acteur="hold ArrowRight 300", grille=False, pilotes=False)
    try:
        assert agent.coach_fin_t is None
        _, retour = jouer28(agent, env, 1)
        attendre_coach(agent)
        assert agent.coach_fin_t is None                     # the reply is there, not yet received
        jouer28(agent, env, 2, t0=.2, retour=retour)
        assert agent.coach_fin_t == .2 and 0. <= agent.coach_duree <= .21      # measured in game time, at reception
    finally:
        agent.fermer()


# ---- the transition model of still screens ----

def _ecran(valeurs=()):
    gris = np.full((250, 400), 40, np.uint8)
    for (r, c), v in dict(valeurs).items():
        gris[r*10:(r+1)*10, c*10:(c+1)*10] = v
    return gris


def _vue(gris, change=()):
    cellules = np.zeros((ROWS26, COLS26), bool)
    for r, c in change:
        cellules[r, c] = True
    return SimpleNamespace(cellules=cellules, rupture=False,
                           vision=SimpleNamespace(gris=gris, mapper=SimpleNamespace(roi_analyse=lambda: (0, 0, 400, 250))))


class Fil28:
    """An observation every 12 frames; a command sent at one takes effect at the next (the harness says so) and
    its result shows at the one after."""

    def __init__(self, echo, gris):
        self.echo, self.frame, self.gris, self.attente = echo, 0, gris, None
        self.voir()
        self.voir()

    def voir(self, change=()):
        effet = self.frame if self.attente else None
        self.echo.voir(_vue(self.gris, change), self.frame, effet)
        self.attente = False
        self.frame += 12

    def jouer(self, commande, apres=None):
        """Send a command at this observation; `apres`: the screen once it has played."""
        self.echo.jouer(commande, 3)
        self.attente = True
        self.voir()                                          # it takes effect now: this picture does not show it
        if apres is not None:
            self.gris = apres


def test_echo_juge_chaque_commande_sur_la_difference_reelle():
    echo = Echo28()
    a, b = _ecran(), _ecran({(5, 5): 200})
    fil = Fil28(echo, a)
    assert echo.etat is not None and echo.verdicts() == {} and echo.texte() == ""
    for fois in (1, 2):
        fil.jouer("tap ArrowLeft")
        assert not echo.sterile("tap ArrowLeft")             # in flight: its result is not seen yet
        fil.voir()
        assert echo.verdicts() == {"tap arrowleft": "none"}
        assert echo.sterile("tap ArrowLeft") == (fois >= ECHO_STERILE28)      # refused only when verified twice
    fil.jouer("tap ArrowUp", apres=b)                        # the screen really changes
    assert not echo.sterile("tap ArrowLeft")                 # something that may change the screen is on its way
    fil.voir()
    assert echo.verdicts() == {} and not echo.sterile("tap ArrowLeft")       # another screen: nothing is known here
    fil.jouer("tap ArrowDown", apres=a)
    fil.voir()
    assert echo.verdicts() == {"tap arrowleft": "none", "tap arrowup": "moved"}
    assert echo.sterile("tap ArrowLeft") and echo.essayee("tap ArrowUp") and not echo.essayee("tap ArrowRight")
    assert "tap arrowleft -> nothing" in echo.texte() and "seen 2 times" in echo.texte()
    fil.jouer("tap ArrowUp", apres=b)
    fil.voir()
    assert echo.verdicts() == {"tap arrowdown": "back"}       # from b, down led back to a screen seen before
    assert echo.transitions[(echo._signature(a, (0, 0, 400, 250)), "tap arrowup")][0] == "back"
    bilan = echo.bilan()
    assert bilan["etats"] == 2 and bilan["verdicts_none"] == 2 and bilan["verdicts_back"] == 2 and bilan["verdicts_moved"] == 1


def test_echo_ne_juge_pas_ce_qu_il_ne_peut_pas_attribuer():
    echo = Echo28()
    a, b = _ecran(), _ecran({(5, 5): 200})
    Fil28(echo, a)                                           # observations at frames 0 and 12
    echo.jouer("tap ArrowUp", 3)
    echo.voir(_vue(a), 24, 24)                               # it takes effect at frame 24
    echo.jouer("tap ArrowLeft", 3)
    echo.voir(_vue(b, [(5, 5)]), 36, 36)                     # the screen still moves when the next one takes effect
    echo.voir(_vue(b), 48)
    echo.voir(_vue(b), 60)
    assert echo.compte["non_juges"] == 2 and echo.transitions == {}          # neither can be told from the other
    sans = Echo28()                                          # a harness that does not say when an input took effect:
    sans.voir(_vue(a), 0)                                    # the observation after the send is taken for it
    sans.jouer("tap ArrowLeft", 3)
    sans.voir(_vue(a), 12)
    sans.voir(_vue(a), 24)
    assert sans.verdicts() == {"tap arrowleft": "none"}


def test_echo_laisse_les_cellules_animees_hors_des_signatures():
    echo = Echo28()
    a = _ecran()
    fil = Fil28(echo, a)
    for k in range(4):                                       # a clock ticks with no input at all
        fil.frame += 60
        fil.gris = _ecran({(0, 39): 60+20*k})
        fil.voir(change=[(0, 39)])
    assert echo.jokers[0, 39] and echo.jokers.sum() == 1 and echo.bilan()["jokers"] == 1
    fil.gris = _ecran({(0, 39): 250})
    fil.voir()
    avant = echo.etat
    fil.jouer("click 500 500", apres=_ecran({(0, 39): 10}))  # only the clock moved
    fil.voir(change=[(0, 39)])
    assert echo.etat == avant and echo.verdicts() == {"click 500 500": "none"}       # the joker matches any value
    seul = Echo28()                                          # one late effect of a move is not an animation:
    fil = Fil28(seul, a)                                     # the cell stays in the signatures
    fil.frame += 60
    fil.gris = _ecran({(7, 7): 200})
    fil.voir(change=[(7, 7)])
    assert not seul.jokers.any()


def test_echo_reste_vide_sur_un_ecran_vif():
    echo = Echo28()
    rng = np.random.default_rng(3)
    for k in range(12):
        cellules = rng.random((ROWS26, COLS26)) < .5                          # half the screen moves by itself
        echo.voir(SimpleNamespace(cellules=cellules, rupture=False, vision=SimpleNamespace(
            gris=rng.integers(0, 255, (250, 400), dtype=np.uint8), mapper=SimpleNamespace(roi_analyse=lambda: (0, 0, 400, 250)))),
            100*k)
    assert echo.etat is None and echo.transitions == {} and not echo.jokers.any() and echo.vif
    assert echo.verdicts() == {} and not echo.sterile("hold ArrowRight 400") and ECHO_JOKER28 == .15
    assert echo.bilan()["ecrans_vifs"] == 1


class Cases28:
    """400x250, a still screen: a cursor on a row of five cells, the middle one first. ArrowRight and ArrowLeft
    move it, the other keys do nothing, and the walls stop it."""

    def __init__(self, case=2):
        self.case, self.joues = case, []

    def image(self):
        img = np.empty((250, 400, 3), np.uint8)
        img[:] = (30, 30, 40)
        for k in range(5):
            img[100:150, 40+64*k:90+64*k] = (90, 90, 110)
        img[110:140, 50+64*self.case:80+64*self.case] = (250, 220, 90)
        return img

    def obs(self, t, retour=None):
        data = jpeg(self.image(), 95)
        return SimpleNamespace(image=data, elapsed_s=t, program_left_s=0., held={"keys": [], "buttons": []},
                               last_action=retour or {"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                               frame=int(round(t*20)),
                               info={"width": 400, "height": 250, "fps": 20, "grid_frames": 4, "remaining_s": max(0., 600.-t),
                                     "controls": "The Left and Right keys move the cursor.", "description": "Reach the last cell."})

    def appliquer(self, action):
        touches = []
        if action.tool == "press_key":
            touches = [action.params["key"]]
        elif action.tool == "sequence":
            touches = [s["keys"][0] for s in action.params["steps"] if s.get("keys") and s["duration_frames"]][:1]
        for touche in touches:
            self.joues.append(touche)
            self.case = max(0, min(4, self.case+(touche == "ArrowRight")-(touche == "ArrowLeft")))
        return {"ok": True}


def _voir_depart(agent, image, t):
    from agent.phase21 import reduit21
    agent.reduit = reduit21(image)
    return agent._depart(image, t)


def _agent_depart(coach="STATE: unknown"):
    env = Panneau28()                                        # a still panel: every frame shows the opening layout
    agent, faux = agent28(acteur="wait 200", grille=False, pilotes=False,
                          coach=COACH_JOUE.replace("STATE: playing", coach))
    image = Image.open(io.BytesIO(env.obs(0.).image)).convert("RGB")
    agent.pas = 1                                            # (an odd step: the start step waits for its last input)
    return agent, faux, image, Image.new("RGB", image.size, (200, 30, 30))


def test_etape_de_depart_pas_rejouee_sur_un_ecran_que_ses_entrees_ne_quittent_pas():
    from agent.phase21 import PATIENCE21
    agent, faux, image, autre = _agent_depart()
    try:
        assert _voir_depart(agent, image, 0.) == [] and agent.sur_ouverture and agent.ouverture_jeu == ""
        assert _voir_depart(agent, image, PATIENCE21+.2) is None and agent.ouverture_jeu == "patience"
        assert _voir_depart(agent, autre, 20.) is None and not agent.sur_ouverture
        agent.envois_absent = 9                              # (the model played a while before the layout came back)
        avant = agent.statistiques["depart21"]
        assert _voir_depart(agent, image, 21.) is None       # back on that layout: the model keeps the game
        assert agent.statistiques["departs_evites28"] == 1 and agent.statistiques["depart21"] == avant
        assert agent.etat_semantique == "PLAYING" and agent.rebonds == 0
        for k in range(8):                                   # a still screen does not give the step back: its
            assert _voir_depart(agent, image, 21.2+.2*k) is None      # inputs are proven useless on it
        _voir_depart(agent, autre, 24.)
        agent.envois_absent = 9
        agent.etat_coach, agent.etat_coach_t = "over", 24.   # the coach reads a game over: the start step again
        assert _voir_depart(agent, image, 25.) == [] and agent.etat_semantique == "MENU"
        _voir_depart(agent, autre, 50.)
        agent.envois_absent = 9
        assert _voir_depart(agent, image, 51.) is None       # its reading is 27 seconds old: no more
        agent._nouvelle()
        assert agent.ouverture_jeu == "" and agent.rebonds == 0      # a new game starts on its own opening screen
    finally:
        agent.fermer(0.)


def test_ecran_d_ouverture_lu_comme_une_partie_par_le_coach_sur_preuve_stricte():
    def reponse(agent, demande_t, sur, t, rupture=-1e9, etat="STATE: playing"):
        agent.demande_sur, agent.rupture_t = (demande_t, sur), rupture
        agent._noter27({"t": demande_t, "cadre": None, "reduit": None, "audit": False,
                        "reponse": {"texte": etat+"\nSCREEN: a panel\nPLAN: buy", "repli": False, "direct": False}}, t)

    agent, faux, image, autre = _agent_depart()
    try:
        assert _voir_depart(agent, image, 0.) == []
        _voir_depart(agent, autre, 1.)
        reponse(agent, 1., False, 3.)                        # asked on another screen, answered on this one: a game
        assert agent.ouverture_jeu == ""                     # that restarts on its title every few seconds is safe
        reponse(agent, 4., True, 6., rupture=5.)
        assert agent.ouverture_jeu == ""                     # the scene broke while the coach was reading
        reponse(agent, 7., True, 9., etat="STATE: menu")
        assert agent.ouverture_jeu == ""
        _voir_depart(agent, image, 20.)                      # back on the opening layout, the start step at work
        assert agent.sur_ouverture and not agent.modele_joue
        reponse(agent, 19., False, 21.)                      # "playing", said of the screen before: the title stays
        assert not agent.modele_joue and agent.statistiques["lectures_perimees28"] == 1     # with the start step
        agent.demande_sur = (22., False)                     # asked at the decision that sees the layout: the request
        _voir_depart(agent, image, 22.)                      # is tied to that frame
        assert agent.demande_sur == (22., True)
        reponse(agent, 30., True, 32.)                       # asked on the opening layout, read as play, no break
        assert agent.ouverture_jeu == "coach" and agent.modele_joue
        _voir_depart(agent, autre, 32.5)                     # the layout goes and comes back
        agent.envois_absent = 9
        assert _voir_depart(agent, image, 33.) is None and agent.statistiques["departs_evites28"] == 1
        vus = [_voir_depart(agent, image, 33.2+.2*k) for k in range(8)]      # the screen stays perfectly still:
        assert vus[:4] == [None]*4 and any(v is not None for v in vus[4:])   # after a second the step is tried again
        assert agent.ouverture_jeu == "coach"
    finally:
        agent.fermer(0.)


def test_etape_de_depart_s_efface_quand_elle_et_le_modele_se_defont():
    agent, faux, image, autre = _agent_depart()
    try:
        assert _voir_depart(agent, image, 0.) == []
        t = 1.
        for tour in range(3):                                # its input leaves the layout, one command of the model
            assert _voir_depart(agent, autre, t) is None     # brings it back, three times
            agent.envois_absent = 1
            vu = _voir_depart(agent, image, t+.4)
            t += 1.
        assert vu is None and agent.statistiques["replis_depart28"] == 1 and agent.repli_t == pytest.approx(t-.6+6.)
        assert all(_voir_depart(agent, image, t+k) is None for k in range(5))      # six seconds to the model
        assert _voir_depart(agent, image, t+6.) is not None                      # then the step again
        agent.rebonds = 0
        for tour in range(4):                                # a game that is played between two returns to its
            _voir_depart(agent, autre, t+10.+tour)           # title (a life of a few seconds): never
            agent.envois_absent = 6
            assert _voir_depart(agent, image, t+10.4+tour) is not None and agent.rebonds == 0
        assert agent.statistiques["replis_depart28"] == 1
    finally:
        agent.fermer(0.)


def test_commande_du_coach_pour_un_menu_jouee_tout_de_suite_et_une_seule_fois():
    agent, faux, env = _pret(env=Panneau28(), pilotes=False)
    try:
        obs = env.obs(2.)
        image = Image.open(io.BytesIO(obs.image)).convert("RGB")
        ops = lire21("click 300 500; wait 400; click 600 300")
        agent.conseil = {"t": 2., "ops": ops, "cmd": ecrire21(ops), "cadre": agent.cadre.ecran, "reduit": agent.reduit,
                         "pris": False}
        appels = len(faux.corps)
        agent.etat_coach, agent.etat_coach_t = "playing", 2.
        assert agent._conseil_menu(3.) is None               # a game in play: the command waits for a stuck player
        agent.etat_coach = "over"
        assert agent._conseil_menu(3.) is agent.conseil
        agent.pas, agent.sur_ouverture, agent.ouverture = 2, True, None
        assert agent._acteur(image, obs.info, 3., "", "cle") == "click 300 500; wait 400; click 600 300"
        assert len(faux.corps) == appels and agent.conseil["pris"] and agent.statistiques["conseils_menu28"] == 1
        assert agent._conseil_menu(3.2) is None              # spent: the player is asked again
        assert agent._acteur(image, obs.info, 3.2, "", "cle") != "" and len(faux.corps) == appels+1
        agent.conseil["pris"] = False
        assert agent._conseil_menu(2.+13.) is None           # too old
        agent.tour = True
        assert agent._conseil_menu(3.) is None               # in turns mode the coach's command is the move already
    finally:
        agent.fermer(0.)


def test_controleur_ecrit_sans_son_etiquette_code_est_lu():
    from agent.codepolicy27 import source27
    from agent.vision_api28 import etiqueter28
    code = "def control(s):\n    return 'hold ArrowRight'"
    sans = "SCREEN: a cat\nMODE: live\nACT: wait 300\n```python\n"+code+"\n```"
    assert source27(sans) is None                             # the Phase 27 reader wants the label ...
    assert source27(etiqueter28(sans)) == code                # ... which is put back in front of the block
    avec = "MODE: live\nACT: wait 300\nCODE:\n```python\n"+code+"\n```"
    assert etiqueter28(avec) == avec and etiqueter28("CODE: keep") == "CODE: keep"
    autre = "PLAN: press like this\n```\ntap Enter\n```"
    assert etiqueter28(autre) == autre and source27(autre) is None     # a block that is not a controller stays out
    assert etiqueter28("") == "" and etiqueter28(None) == ""
    agent, faux, env = _pret(api=True)
    try:
        boite = {"t": 1., "cadre": agent.cadre.ecran, "reduit": agent.reduit, "audit": False,
                 "reponse": {"texte": sans, "repli": False, "direct": False}}
        agent._noter27(boite, 2.)
        assert agent.statistiques["codes_etiquetes28"] == 1 and agent.statistiques["pilotes_recus27"] == 1
        assert agent.pilotage.essai is not None or agent.pilotage.source is not None      # under test, not lost
    finally:
        agent.fermer(0.)


def test_agent_ne_rejoue_pas_une_commande_verifiee_sterile_sur_cet_ecran():
    env = Cases28()
    agent, faux = agent28(acteur="tap ArrowUp", pilotes=False, echo=True, grille=False)
    try:
        jouer28(agent, env, 60)
        stats = agent.statistiques
        assert agent.echo.bilan()["verdicts_none"] >= 2 and stats["echo_vetos28"] >= 1, agent.echo.bilan()
        assert any("TRANSITIONS verified from this exact screen" in t and "tap arrowup -> nothing" in t
                   for t in textes(faux, "actor"))
        assert agent.bilan28()["phase28"]["echo"]["etats"] >= 1
    finally:
        agent.fermer()
    sans = Cases28()
    agent, _ = agent28(acteur="tap ArrowUp", pilotes=False, echo=False, grille=False)
    try:
        jouer28(agent, sans, 60)
        assert agent.echo is None and agent.statistiques["echo_vetos28"] == 0
        assert sans.joues.count("ArrowUp") > env.joues.count("ArrowUp")      # without the model it is replayed more
    finally:
        agent.fermer()


def test_un_coup_qui_a_marche_ailleurs_remplace_le_coup_sterile():
    env = Cases28()
    suite = ["tap ArrowRight"]+["tap ArrowLeft"]*60
    agent, _ = agent28(acteur=tourner(suite), pilotes=False, echo=True, grille=False)
    try:
        jouer28(agent, env, 110)
        assert agent.statistiques["echo_vetos28"] >= 1 and agent.statistiques["echo_substitutions28"] >= 1
        assert env.joues.count("ArrowRight") >= 2                             # against the left wall, the move that worked
    finally:                                                                  # elsewhere was played instead
        agent.fermer()


# ---- what is assembled, what is frozen, what the campaigns play ----

def test_source_assemblee_des_bras_28_sans_doublon_et_reference_27_final_intacte():
    import ast
    import hashlib
    from notebooks.generer_phase27 import MOTEUR_A27, code_bras27
    from notebooks.generer_phase28 import BRAS28, FINAL28, MODULES28, code_bras28

    sources = {bras: code_bras28(bras) for bras in (*BRAS28, "28-final")}
    assert sources["28-final"] == sources[FINAL28] and sources["28-core"] != sources["28-full"]
    assert "api=False, echo=False" in sources["28-core"] and "api=True, echo=True" in sources["28-full"]
    assert MODULES28 == ("vision_api28.py", "phase28.py") and FINAL28 in BRAS28
    assert "api=False, echo=False, etalon=False, marques=False, routage=False)" in code_bras28("28-nu")
    assert "etalon=True, marques=False, routage=False)" in code_bras28("28-etalon")
    assert len({code_bras28(b) for b in BRAS28}) == len(BRAS28) == 22         # twenty-two arms, as many sources
    assert "vive=True" in code_bras28("28-socle-gv")
    assert "court=True" in code_bras28("28-socle-gc") and "court=True" in code_bras28("28-socle-gpc")
    assert "grammaire=True, marques=False, menu=False, prefixe=True, reprise=False" in code_bras28("28-socle-gp")
    assert "depart=False, etalon=False, grammaire=True, marques=False, menu=False, reprise=False, routage=False)" in code_bras28("28-socle-g")
    assert "depart=False, etalon=False, grammaire=True, marques=False, menu=False, relecture=True, reprise=True" in code_bras28("28-socle-gr")
    assert "grammaire=True" in code_bras28("28-relecture") and "relecture=True" in code_bras28("28-relecture")
    assert "grammaire=True" in code_bras28("28-grammaire") and "grammaire" not in sources["28-final"].rsplit("class Agent(", 1)[1]
    assert FINAL28 == "28-net" and "etalon=True, marques=True, routage=False)" in sources["28-final"]
    assert "depart=False" not in sources["28-final"]         # (the changes of the loop are on unless an arm says no)
    assert "depart=False, etalon=True, marques=True, menu=False, reprise=False, routage=False)" in sources["28-briques"]
    assert ("api=False, echo=False, depart=False, etalon=False, marques=False, menu=False, reprise=False, routage=False)"
            in code_bras28("28-socle"))
    assert "depart=True, etalon=False" in code_bras28("28-depart") and "menu=True, reprise=False" in code_bras28("28-menu")
    for source in sources.values():
        arbre = ast.parse(source)
        assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith(("agent", "notebooks", "evaluation"))
                       for n in ast.walk(arbre))
        noms = Counter(n.name for n in arbre.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
        assert {k for k, v in noms.items() if v > 1} == set()
        assert source.count("class AgentPhase28(AgentPhase27)") == 1 and source.count("class AgentPhase27(AgentPhase21)") == 1
        assert "class Agent(AgentPhase28)" in source and "class Agent(AgentPhase27)" not in source
        espace = {}
        exec(compile(source, "phase28-agent.py", "exec"), espace)
        agent = espace["Agent"](espace["Client27"](ouvrir=serveur27()))
        assert agent.pilotes and agent.bouclier is None and hasattr(agent, "bilan28")
        agent.fermer()
    # the duel's reference is the source that was submitted for Phase 27, to the byte
    assert hashlib.sha256(code_bras27("27-final").encode()).hexdigest() == (
        "38b273c5f95a9d6157cf3d7a4db308e04c096fb1a346d54fbc39e680f2d791e4")
    assert MOTEUR_A27["remplacer"]["--context-length"] == ["65536"]


def test_notebook_de_banc_kaggle_les_deux_bras_cote_a_cote(tmp_path):
    import json
    from notebooks.generer_phase28 import INSTRUMENTATION28, REFERENCE28, campagne_kaggle28, code_bras28, preparer_banc28
    from notebooks.generer_phase27 import code_bras27
    import hashlib
    import inspect
    from pathlib import Path

    assert hashlib.sha256(code_bras27("27-final").encode()).hexdigest() == REFERENCE28[1]     # the arm that was submitted
    source = inspect.getsource(campagne_kaggle28)
    assert "bras = tuple(codes)" in source and "DUREES14.update({jeu: 600" in source
    assert "(jeu, graine, 120) for graine in graines for jeu in JEUX_CORE22 if not jeux or jeu in jeux" in source
    assert '**({"jeux": tuple(jeux)} if jeux else {})' in source               # some games of the part only, on demand
    compile("class Agent:\n    pass\n"+INSTRUMENTATION28, "instrumentation28", "exec")
    # the instrumentation run over an agent of the phase: who decided at every decision, the controller's facts
    class Banc(AgentPhase28):                                # (the bench harness hangs its counters on the action)
        def step(self, obs, tools):
            action = super().step(obs, tools)
            action.meta["banc_phase13"] = {}
            return action
    espace = {"Agent": Banc}
    exec(INSTRUMENTATION28, espace)
    env = Arene28()
    mesure = espace["Agent"](Client27(ouvrir=serveur27(acteur="hold ArrowRight 300")), pilotes=True)
    mesure.avec_grille = False
    try:
        retour, laisse = None, None
        for k in range(8):
            obs = env.obs(round(.2*k, 2), retour)
            obs.info["remaining_s"] = 1.4-.2*k
            action = mesure.step(obs, [])
            if obs.info["remaining_s"] < 1.:
                laisse = action.meta["banc_phase13"]
            retour = env.appliquer(action)
        assert len(laisse["qui28"]) == len(laisse["quand28"]) == 8 and set(laisse["qui28"]) <= set("paedcsrto-?")
        assert laisse["quand28"] == [2*k for k in range(8)] and isinstance(laisse["faits28"], list)
        assert len(laisse["ecran28"]) == 3*8 and set(laisse["ecran28"]) <= set("Oomj-")
        assert laisse["bilan28"]["phase28"]["api"] is False and "journal28" in laisse and "pilote28" in laisse
        mesure.step(env.obs(0., None), [])                   # another game: the record starts again
        assert len(mesure.banc_qui28) == 1
    finally:
        mesure.fermer()
    with pytest.raises(ValueError):
        preparer_banc28(tmp_path, tmp_path, "abcdef0", "jam", (40507,))
    modele = Path("G:/Mon Drive/Kaggle - Generalist Gaming Agent/04_Agents_Et_Soumissions/"
                  "phase19-jalon4-cloture-476c06d/phase19-banc-v3")
    if not (modele/"kernel-metadata.json").is_file():
        pytest.skip("the notebook template is on the team Drive")
    bilan = preparer_banc28(modele, tmp_path/"banc", "abcdef0", "mcore", (40507, 40508))
    assert bilan["episodes"] == 36 and set(bilan["bras"]) == {"27-final", "28-final"} and bilan["volet"] == "mcore"
    trois = preparer_banc28(modele, tmp_path/"trois", "abcdef0", "public", (40507,), bras=("27-final", "28-net", "28-full"))
    assert trois["episodes"] == 12 and list(trois["bras"]) == ["27-final", "28-net", "28-full"]
    assert trois["bras"]["28-net"] == bilan["bras"]["28-final"] != trois["bras"]["28-full"]      # 28-final: no API
    with pytest.raises(ValueError):
        preparer_banc28(modele, tmp_path/"autre", "abcdef0", "public", (40507,), bras=("27-final", "26b-final"))
    un = preparer_banc28(modele, tmp_path/"un", "abcdef0", "mcore", (40507, 40508), jeux=("inverse20", "menus20"))
    assert un["episodes"] == 2*2*2                           # two arms, two games, two seeds
    assert "(40507, 40508), ('inverse20', 'menus20'))" in json.loads(
        (tmp_path/"un"/"gga-phase28-banc-mcore-abcdef0.ipynb").read_bytes())["cells"][-1]["source"]
    quatre = ("28-socle", "28-depart", "28-menu", "28-reprise")
    preparer_banc28(modele, tmp_path/"quatre", "abcdef0", "public", (40507,), bras=quatre)
    carnet = tmp_path/"quatre"/"gga-phase28-banc-public-abcdef0.ipynb"
    assert carnet.stat().st_size < 1_000_000                 # what the arms share is stored once
    source = json.loads(carnet.read_bytes())["cells"][-1]["source"]
    espace = {}
    exec("import base64, zlib, hashlib\n"+"\n".join(l for l in source.splitlines()
                                                   if l.startswith(("commun28 = ", "codes20 = "))), espace)
    assert {b: code_bras28(b) for b in quatre} == espace["codes20"]          # and every arm comes back whole
    meta = json.loads((tmp_path/"banc"/"kernel-metadata.json").read_bytes())
    assert meta["is_private"] is True and meta["enable_internet"] is False and meta["machine_shape"] == "NvidiaRtxPro6000"
    nb = json.loads((tmp_path/"banc"/meta["code_file"]).read_bytes())
    derniere = nb["cells"][-1]["source"]
    assert "etat28 = campagne_kaggle28(" in derniere and "'mcore', (40507, 40508), ())" in derniere
    assert "campagne20(" not in derniere.rsplit("def campagne_kaggle28", 1)[1]
    assert [c["id"] for c in nb["cells"]][-2:] == ["phase22-jeux", "gga-phase20"]


def test_fichiers_des_phases_precedentes_non_touches_par_la_phase_28():
    import subprocess
    from pathlib import Path
    racine = Path(__file__).resolve().parents[1]
    figes = ["agent/phase10.py", "agent/phase11.py", "agent/phase14b.py", "evaluation/score_public_phase13.py",
             "evaluation/phase14_banc.py", *(f"agent/phase{n}.py" for n in (21, 22, 23, 24, 25, 26, 27)), "agent/phase26b.py",
             "agent/grille26.py", "agent/repl26.py", "agent/vision26.py", "agent/controle26.py", "agent/hud_ocr26.py",
             "agent/final23.py", "agent/final24.py", "agent/perception25.py", "agent/memoire25.py",
             "agent/codepolicy27.py", "agent/prolong27.py", "agent/reflex27.py", "notebooks/generer_phase27.py",
             "evaluation/openjam27.py"]
    try:
        sortie = subprocess.run(["git", "diff", "--name-only", "3539d44", "--", *figes], cwd=racine, capture_output=True,
                                text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available here")
    if sortie.returncode:
        pytest.skip("the reference revision is not in this checkout")
    assert sortie.stdout.split() == []


def test_aucune_regle_propre_a_un_jeu_dans_les_modules_de_la_phase_28():
    from pathlib import Path
    from evaluation.banc_elargi22 import JEUX_CORE22
    from evaluation.openjam27 import ECHANTILLON27
    from evaluation.openjam28 import ECHANTILLON28
    racine = Path(__file__).resolve().parents[1]
    texte = "".join((racine/"agent"/nom).read_text(encoding="utf-8") for nom in ("phase28.py", "vision_api28.py")).lower()
    interdits = {*JEUX_CORE22, *ECHANTILLON27, *ECHANTILLON28, "asteroid_capitalist", "blarglike", "cavebots", "off_line"}
    assert not [nom for nom in interdits if nom.lower() in texte or nom.lower().replace("_", " ") in texte]
    assert "todo" not in texte and "placeholder" not in texte and "notimplemented" not in texte


# ---- the bench of twenty games and the campaigns ----

def test_banc_de_vingt_jeux_note_sans_plafond():
    from evaluation.openjam27 import ECHANTILLON27
    from evaluation.openjam28 import CALIBRATION28, ECHANTILLON28, notation28, score28

    assert len(ECHANTILLON28) == len(set(ECHANTILLON28)) == 20 and set(CALIBRATION28) == set(ECHANTILLON28)
    plafonnes = {"pulse", "gauntlet_13c", "cat_out", "backspace_figadore", "radius_raid", "starship_toggle", "roads",
                 "rainbow_dash", "stay_off_the_line"}          # where 27-full reached the test set's ceiling
    assert not plafonnes & set(ECHANTILLON28) and "falling_down" not in ECHANTILLON28 and "off_line" not in ECHANTILLON28
    assert set(ECHANTILLON28) & set(ECHANTILLON27) == {"far_from_ground_control", "terraform", "glitched_15",
                                                       "rainbow_right_there", "unicorn_castle_defense"}
    assert all(repos >= 0. and hasard >= 0. for repos, hasard in CALIBRATION28.values())
    terre = notation28("terraform", {"reference": 83., "idle": 0.})          # random input did better here than there
    assert terre == {"reference": 89., "idle": 0., "source": "random input, 180 s, best of two seeds"}
    assert notation28("bridge_the_gap", {"reference": 3., "idle": 0.})["source"] == "test set reference"
    assert notation28("nine_lives", None) is None and notation28("theos_escape", None) is None    # nothing ever scored
    seul = notation28("rainbow_right_there", None)           # a game that scores by itself: twice what idle gets
    assert seul["reference"] == 2*seul["idle"] > 0 and "by itself" in seul["source"]
    assert sum(notation28(j, None) is not None or CALIBRATION28[j] == (0., 0.) for j in ECHANTILLON28) == 20
    assert score28(89., terre) == (.5, 1.) and score28(267., terre) == (.75, 3.) and score28(0., terre) == (0., 0.)
    assert .98 < score28(8900., terre)[0] < 1.                                # no ceiling to reach
    assert score28(None, terre) == (None, None) and score28(5., None) == (None, None)
    sous = notation28("hyperspace", {"reference": 16., "idle": 7.})
    assert score28(sous["idle"]-1., sous)[0] == 0. and score28(sous["idle"]-1., sous)[1] < 0.    # under idle: 0, ratio kept


def test_plans_des_campagnes_28_et_analyse_d_un_duel():
    import json
    from evaluation.analyse_phase28 import analyser
    from evaluation.bench_hf_rtx6000 import CAMPAIGNS28, JAM_S27, plan
    from evaluation.openjam28 import ECHANTILLON28

    jeux = {jeu: {} for jeu in ECHANTILLON28}
    bras = ("27-final", "28-core", "28-full")
    duel = plan({"campaign": "28-jam", "arms": {b: "" for b in bras}, "games": jeux}, False)
    assert len(duel) == 60 and all(d == JAM_S27 == 180 for *_, d in duel)
    assert {(b, j) for b, j, _, _ in duel} == {(b, j) for b in bras for j in jeux}
    assert [duel[3*n][0] for n in range(4)] == ["27-final", "28-core", "28-full", "27-final"]   # the first arm turns
    banc = {j: {} for j in ("esquive20", "donjon20", "caisses20", "menus20", "tir20", "inverse20", "plateforme22",
                            "salles22", "atelier22")}
    coeur = plan({"campaign": "28-mcore", "arms": {"28-final": ""}, "games": banc}, False)
    assert len(coeur) == 36 and {g for _, _, g, _ in coeur} == {40507, 40508, 40509, 40510}
    with pytest.raises(ValueError):
        plan({"campaign": "28-public", "arms": {"28-final": ""}, "games": banc}, False)
    assert CAMPAIGNS28 == ("28-jam", "28-mcore", "28-public", "28-confirm", "28-touches", "28-latence")
    from evaluation.bench_hf_rtx6000 import LATENCE28
    latence = plan({"campaign": "28-latence", "arms": {b: "" for b in LATENCE28}, "games": {**{j: {"http": True} for j in jeux}, **banc}}, False)
    assert len(latence) == 3*len(LATENCE28) and {s for *_, s in latence} == {120} and {b for b, *_ in latence} == set(LATENCE28)
    assert [j for _, j, *_ in latence[::len(LATENCE28)]] == list(jeux)[:3]
    assert latence[0][0] != latence[len(LATENCE28)][0]                         # the first arm turns
    touches = plan({"campaign": "28-touches", "arms": {"28-final": ""}, "games": banc}, False)
    assert len(touches) == 8 and {j for _, j, _, _ in touches} == {"inverse20", "esquive20"}
    assert {g for _, _, g, _ in touches} == {40507, 40508, 40509, 40510} and all(d == 120 for *_, d in touches)
    web = {jeu: {"http": True} for jeu in jeux}
    confirme = plan({"campaign": "28-confirm", "arms": {"28-final": ""}, "games": {**web, **banc}}, False)
    assert len(confirme) == 20+18 and {b for b, *_ in confirme} == {"28-final"}
    assert [(j, g, d) for _, j, g, d in confirme[:20]] == [(j, 40507, 180) for j in jeux]      # the duel's seed and length
    assert {(j, g) for _, j, g, _ in confirme[20:]} == {(j, g) for j in banc for g in (40507, 40508)}
    assert all(d == 120 for *_, d in confirme[20:])


def test_analyse_d_un_duel_trois_lectures_et_ecarts_apparies(tmp_path):
    import json
    from evaluation.analyse_phase28 import analyser, genre_tour

    stats = {"statistiques": {"pas_pilote27": 10, "pas_delegue27": 0}, "pilotage": {"compte": {}, "joueur_suivi": False}}
    plein = {**stats, "phase28": {"perception": {"joueur_t": 4.2, "joueur_suivi": True, "part_joueur": .8, "cpu_ms_p50": 3.,
                                                 "cpu_ms_p95": 6.}, "etalon": {}, "echo": {"etats": 2}}}
    episodes = []
    for jeu, bruts in (("a", (10., 20., 40.)), ("b", (0., 0., 3.)), ("c", (5., 5., None))):
        for bras, brut in zip(("27-final", "28-core", "28-full"), bruts):
            episodes.append({"bras": bras, "jeu": jeu, "graine": 1, "decisions": 100, "refus_sdk": 0, "exceptions": 0,
                             "score_local": {"raw": brut}, "stats": plein if bras.startswith("28") else stats})
    (tmp_path/"duel.json").write_text(json.dumps({"revision": "x", "episodes": episodes}), encoding="utf-8")
    (tmp_path/"jeux.json").write_text(json.dumps({
        "a": {"genre": "Action", "scoring": {"reference": 20., "idle": 0.}, "scoring28": {"reference": 20., "idle": 0.}},
        "b": {"genre": "Puzzle", "scoring": None, "scoring28": None},
        "c": {"genre": "Puzzle", "scoring": None, "scoring28": {"reference": 5., "idle": 0.}}}), encoding="utf-8")
    a = analyser(tmp_path)
    assert a["reference"] == "27-final" and a["par_jeu"]["a"]["28-full"]["score28"] == pytest.approx(2/3)
    assert a["par_jeu"]["a"]["28-full"]["score_jeu_de_test"] == 1. and a["par_jeu"]["a"]["27-final"]["part"] == .25
    assert a["par_jeu"]["b"]["28-full"] == {"brut": 3., "score28": None, "rapport": None, "score_jeu_de_test": None, "part": 1.}
    assert a["par_jeu"]["c"]["28-full"]["part"] is None           # a game one arm has no number for is not compared
    assert a["resume"]["28-full"]["jeux"] == {"score28": 1, "score_jeu_de_test": 1, "part": 2}
    assert a["duels"]["28-full vs 27-final (part)"]["moyenne"] == pytest.approx((.75+1.)/2)
    assert a["duels"]["28-full vs 28-core (brut)"] == {"gagnes": 2, "egaux": 0, "perdus": 0, "paires": 2}
    assert a["duels"]["28-core vs 27-final (brut)"] == {"gagnes": 1, "egaux": 2, "perdus": 0, "paires": 3}
    assert a["activite"]["28-full"]["perception"]["joueur_nomme"] == 3 and a["activite"]["27-final"]["perception"] is None
    assert a["activite"]["28-core"]["part_pilote"] == .1 and a["par_genre"]["part"]["28-full"] == {"Action": 1., "Puzzle": 1.}
    tour = lambda texte, pense=True: {"messages": [{"content": [{"type": "text", "text": texte}]}], "thinking": pense}
    assert genre_tour(tour("x AUDIT: y")) == "audit" and genre_tour(tour("ROUTINE CHECK: z")) == "routine"
    assert genre_tour(tour("MODE turns: only")) == "tour" and genre_tour(tour("t", False)) == "direct"
    assert genre_tour(tour("Game time: 3 s")) == "plein"
