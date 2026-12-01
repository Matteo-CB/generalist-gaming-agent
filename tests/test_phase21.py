"""Tests of the Phase 21 agent: its command language, its programs against the harness's own checks and frame
schedule, its pixels, its start step and its loop with a scripted model. No GPU, no browser, no network."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("gga.protocol")
from gga.inputs import schedule
from gga.protocol import validate

import agent.phase21 as p21
from evaluation.phase13_gpu import INSTRUMENTATION13
from evaluation.phase14_banc import INSTRUMENTATION14
from evaluation.phase19_gpu import INSTRUMENTATION19
from notebooks.generer_phase20 import empreinte20
from notebooks.generer_phase21 import code21, preparer_qualification21

L, H = 1280, 720
SOURCE = Path.home()/"Generalist-Gaming-Agent"/"travail-phase19"/"phase19-banc-v1"
avec_source = pytest.mark.skipif(not (SOURCE/"kernel-metadata.json").is_file(), reason="notebook source absent")
PUBLICS = ("asteroid", "blarglike", "cavebots", "off_line", "off-line", "capitalist")
INEDITS = ("esquive20", "donjon20", "caisses20", "colonie20", "menus20", "tir20", "inverse20")
PROGRAMMES = (
    "hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight",
    "clicks 480 520 15; click 850 200",
    "hold w+Mouse 610 340 600; hold d+Mouse 650 330",
    "tap Space 3; tap ArrowDown; tap Enter",
    "drag 700 500 300 500; wait 200",
    "move 100 900 250; rclick 999 999; click 0 0",
    "type hello world; tap Enter",
    "clicks 500 500 40; clicks 500 500 40; clicks 500 500 40",
    "hold Mouse; hold a+d+w+s+Space+Shift 3000",
    "tap 1; tap 2 4; hold Space",
    "wait 3000; wait 3000; wait 3000",
)


def jpeg(image):
    tampon = io.BytesIO()
    image.save(tampon, format="JPEG", quality=92)
    return tampon.getvalue()


def ecran(fond, rectangles=(), taille=(L, H)):
    image = Image.new("RGB", taille, fond)
    dessin = ImageDraw.Draw(image)
    for boite, couleur in rectangles:
        dessin.rectangle(boite, fill=couleur)
    return image


TITRE = ecran((20, 20, 40), [((440, 150, 840, 230), (250, 220, 60)), ((540, 330, 740, 400), (60, 200, 90)),
                             ((540, 440, 740, 510), (200, 60, 60))])
JEU = ecran((90, 140, 200), [((0, 600, 1280, 720), (70, 50, 30)), ((300, 540, 340, 600), (240, 240, 240)),
                             ((900, 200, 960, 260), (250, 60, 60))])


def jeu_mobile(i):
    """A play frame whose player moves: the screen changes at every step."""
    x = 100+37*(i % 28)
    return ecran((90, 140, 200), [((0, 600, 1280, 720), (70, 50, 30)), ((x, 480, x+140, 600), (240, 240, 240)),
                                  ((1100-x//2, 100, 1300-x//2, 300), (250, 60, 60))])


def obs(image, t, retour=None, controles="Arrow keys to move. Press Space to start.", brief="Reach the flag."):
    return SimpleNamespace(image=jpeg(image), elapsed_s=t, frames=[], last_action=retour if retour is not None else {},
                           info={"description": brief, "controls": controles, "width": image.size[0],
                                 "height": image.size[1], "remaining_s": 180-t})


class Modele:
    """A scripted model: actor lines in order (the last one repeats), one coach text."""

    def __init__(self, lignes=("hold ArrowRight",), coach="STATE: playing\nSCREEN: a field\nSCORE: 12\nLEARNED: right moves\n"
                                                           "PLAN: keep right"):
        self.lignes, self.coach, self.acteur, self.coachs, self.panne = list(lignes), coach, [], [], False

    def demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        if not ligne:
            self.coachs.append({"texte": texte, "images": len(images)})
            if isinstance(self.coach, Exception):
                raise self.coach
            return self.coach
        if self.panne:
            raise TimeoutError("model down")
        self.acteur.append({"texte": texte, "temperature": temperature, "taille": images[0].size, "systeme": systeme})
        return self.lignes[min(len(self.acteur)-1, len(self.lignes)-1)]


def jouer(agent, images, debut=0., pas=.2, retour=None, **options):
    """Feed the frames one grid point apart; returns the actions."""
    actions = []
    for i, image in enumerate(images):
        actions.append(agent.step(obs(image, debut+i*pas, retour if i else {}, **options), []))
        if agent.coach.fil is not None:
            agent.coach.fil.join()
    return actions


def agent_en_jeu(modele):
    """An agent for frames of play: the tests feed it from 4 s on, past the time an opening screen is taken."""
    return p21.AgentPhase21(modele)


# ---- the command language ----

@pytest.mark.parametrize("ligne", [l for l in p21.COMMANDES21.splitlines() if l.startswith("  ") and "X" not in l
                                   and "KEY" not in l and "MS" not in l and "TEXT" not in l])
def test_the_examples_shown_to_the_model_read_back_unchanged(ligne):
    assert p21.ecrire21(p21.lire21(ligne)) == ligne.strip()


def test_reply_noise_is_left_out_and_synonyms_are_read():
    assert p21.ecrire21(p21.lire21("Sure!\n`press Space`; **hover 10 20**; swipe 1 2 3 4; sleep 50\nmore")) == \
        "tap Space; move 10 20; drag 1 2 3 4; wait 50"
    assert p21.ecrire21(p21.lire21("SCREEN: x\nACT: click 5 6\nPLAN: y")) == "click 5 6"
    assert p21.ecrire21(p21.lire21("ArrowRight 300; up+SPACE; KeyW; nonsense 3 4")) == \
        "hold ArrowRight 300; hold ArrowUp+Space; hold w"
    assert p21.lire21("I think the best move is to wait for the enemy") == []
    assert p21.lire21("") == [] and p21.lire21(None) == []


def test_numbers_are_bounded_and_digit_keys_are_keys():
    assert p21.ecrire21(p21.lire21("click 5000 -3; clicks 1 1 900; hold a 99999; tap 1; tap 2 4; tap w 99")) == \
        "click 999 0; clicks 1 1 40; hold a 3000; tap 1; tap 2 4; tap w 20"
    assert p21.lire21("click 5; drag 1 2 3; scroll 1 1 0; tap; hold; type") == []
    assert len(p21.lire21("; ".join(["tap a"]*30))) == 12


def test_key_names_follow_the_harness():
    from gga.protocol import valid_key
    for mot in ("space", "SPACEBAR", "esc", "Return", "left", "UpArrow", "KeyW", "digit7", "f5", "W", ";", "shift"):
        assert valid_key(p21.touche21(mot)), mot
    assert p21.touche21("W") == "w" and p21.touche21("f5") == "F5" and p21.touche21("Digit7") == "7"
    assert p21.touche21("banana") is None and p21.touche21("") is None and p21.touche21("é") is None


# ---- programs against the harness ----

@pytest.mark.parametrize("taille", [(1280, 720), (640, 640), (320, 200)])
@pytest.mark.parametrize("programme", PROGRAMMES)
@pytest.mark.parametrize("pointeur", [None, (3, 4)])
def test_every_program_passes_the_harness_checks(programme, taille, pointeur):
    action, engage, apres = p21.compiler21(p21.lire21(programme), *taille, pointeur)
    validate(action.tool, action.params, *taille)
    assert 0 <= engage <= p21.ENGAGE21
    if action.tool == "sequence":
        pas = action.params["steps"]
        assert len(pas) <= 200 and sum(s["duration_frames"] for s in pas) <= p21.PROGRAMME21
        assert pas[-1]["keys"] == [] and pas[-1]["buttons"] == [] and pas[-1]["duration_frames"] == 0
        assert schedule(pas, 0, set(), set(), pointeur)[2] == 0       # the one-frame rule delays no step


def test_a_click_is_two_frames_down_and_fast_clicks_are_ten_per_second():
    action, engage, pointeur = p21.compiler21(p21.lire21("clicks 500 500 5; click 100 100"), L, H)
    pas = action.params["steps"]
    debuts, fin, _ = schedule(pas, 0, set(), set())
    appuis = [d for d, s in zip(debuts, pas) if s["buttons"]]
    assert appuis == [0, 2, 4, 6, 8, 10] and fin == 13
    assert pas[10]["duration_frames"] == 2 and (pas[10]["x"], pas[10]["y"]) == (128, 72) == pointeur
    assert engage == pytest.approx(13/20)


def test_the_last_open_hold_is_not_part_of_the_timed_part():
    action, engage, _ = p21.compiler21(p21.lire21("hold ArrowRight 500; tap Space; hold ArrowRight"), L, H)
    pas = action.params["steps"]
    assert [s["duration_frames"] for s in pas] == [10, 2, 1, p21.TRAINE21, 0]
    assert "x" not in pas[0] and engage == pytest.approx(13/20)
    action, engage, _ = p21.compiler21(p21.lire21("hold a; hold d"), L, H)
    assert [s["duration_frames"] for s in action.params["steps"]] == [p21.TENUE21, p21.TRAINE21, 0]
    assert p21.compiler21(p21.lire21("wait 3000; wait 3000"), L, H)[1] == p21.ENGAGE21


def test_one_command_goes_out_as_the_plain_tool():
    def outil(texte, **options):
        action = p21.compiler21(p21.lire21(texte), L, H, **options)[0]
        validate(action.tool, action.params, L, H)
        return action.tool, action.params

    assert outil("click 999 999") == ("click", {"x": 1279, "y": 719})
    assert outil("rclick 0 0") == ("click", {"x": 0, "y": 0, "button": "right"})
    assert outil("tap Enter") == ("press_key", {"key": "Enter"})
    assert outil("move 500 500")[0] == "move" and outil("drag 0 0 999 999")[0] == "drag"
    assert outil("tap a; scroll 500 500 -300; tap b") == ("scroll", {"x": 640, "y": 360, "dy": -300})
    assert outil("tap Space 3")[0] == "sequence" and outil("hold a 300")[0] == "sequence"
    assert p21.compiler21([], L, H)[0].tool == "skip"
    # the harness keeps refusing programs: the first command as the nearest plain tool
    assert outil("hold a+d 300; click 1 1", sequence=False) == ("hold_keys", {"keys": ["a", "d"], "duration_ms": 300})
    assert outil("clicks 500 500 9; tap a", sequence=False)[0] == "click"
    assert outil("wait 300", sequence=False)[0] == "skip"


def test_the_grid_covers_the_game_area():
    action, _, pointeur = p21.compiler21(p21.lire21("click 0 0"), L, H, cadre=(320, 60, 960, 660))
    assert action.params == {"x": 320, "y": 60}
    action, _, pointeur = p21.compiler21(p21.lire21("click 999 999"), L, H, cadre=(320, 60, 960, 660))
    assert action.params == {"x": 959, "y": 659} == dict(zip("xy", pointeur))
    action = p21.compiler21(p21.lire21("hold Mouse 500"), L, H)[0]
    assert (action.params["steps"][0]["x"], action.params["steps"][0]["y"]) == (640, 360)


# ---- pixels ----

def test_the_game_area_is_found_inside_a_flat_page():
    page = ecran((255, 255, 255), [((400, 100, 880, 580), (30, 30, 60)), ((500, 200, 560, 260), (250, 80, 80))])
    x0, y0, x1, y1 = p21.contenu21(page)
    assert abs(x0-400) <= 4 and abs(y0-100) <= 4 and abs(x1-881) <= 4 and abs(y1-581) <= 4
    assert p21.contenu21(JEU) is None
    assert p21.contenu21(ecran((9, 9, 9))) == (640, 360, 640, 360)
    cadre = p21.Cadre21()
    cadre.voir(page, L, H)
    assert cadre.ecran[0] < 400 < 880 < cadre.ecran[2] and cadre.ecran[2]-cadre.ecran[0] < 600
    vue = cadre.vue(page)
    assert vue.size == (cadre.image[2]-cadre.image[0], cadre.image[3]-cadre.image[1]) and max(vue.size) < 600
    cadre.voir(JEU, L, H)                       # the game reaches the page edge: the whole frame from now on
    cadre.voir(page, L, H)
    assert cadre.plein and cadre.ecran is None and cadre.vue(page).size == (1024, 576)


def test_a_small_canvas_is_enlarged_and_the_grid_keeps_the_size():
    petit = ecran((10, 60, 10), [((20, 20, 60, 60), (250, 250, 250))], taille=(160, 120))
    assert p21.Cadre21().vue(petit).size == (480, 360)
    assert p21.quadriller21(JEU).size == JEU.size
    assert np.abs(np.asarray(p21.quadriller21(JEU), dtype=int)-np.asarray(JEU, dtype=int)).mean() < 6


def test_a_screen_keeps_its_name_under_a_small_change_and_its_layout_tells_it():
    compteur = JEU.copy()
    ImageDraw.Draw(compteur).rectangle((20, 20, 30, 28), fill=(255, 255, 255))
    assert p21.cle21(p21.reduit21(JEU)) == p21.cle21(p21.reduit21(compteur))
    assert p21.cle21(p21.reduit21(JEU)) != p21.cle21(p21.reduit21(TITRE))
    titre, jeu = p21.Ecran21(TITRE), p21.Ecran21(JEU)
    survol = TITRE.copy()
    ImageDraw.Draw(survol).rectangle((540, 440, 740, 510), fill=(255, 120, 120))
    assert titre.lisible() and titre.montre(titre) == 1. and jeu.montre(titre) < .2
    assert p21.Ecran21(survol).montre(titre) > p21.MEME_ECRAN21
    assert not p21.Ecran21(ecran((0, 0, 0))).lisible() and titre.montre(p21.Ecran21(ecran((0, 0, 0)))) == 0.


def test_start_candidates_come_from_the_controls_text():
    assert p21.candidats21("Arrow keys to move. Press Space to start.") == ["tap Space"]
    assert p21.candidats21("WASD to move. Press R to restart; Enter to continue.") == ["tap r", "tap Enter"]
    clics = p21.candidats21("Click to play. Mouse to aim.")
    assert clics[:2] == ["click 500 200", "click 500 260"] and len(clics) == len(p21.BALAYAGE21)
    defaut = p21.candidats21("Use the mouse.")
    assert defaut[:3] == ["tap Space", "tap Enter", "click 500 200"] and len(defaut) == 15 == len(p21.candidats21(None))
    assert p21.candidats21("A new game begins when you press any key.") == ["tap Space"]
    assert all(p21.lire21(c) for c in clics+defaut)


# ---- the loop ----

def test_the_opening_screen_is_left_by_code_and_the_input_that_worked_comes_first_next_time():
    modele = Modele(coach="STATE: menu\nSCREEN: title\nSCORE: ?\nLEARNED: nothing\nPLAN: press a key")
    agent = p21.AgentPhase21(modele)
    actions = jouer(agent, [TITRE]*5+[JEU, JEU], controles="Use the mouse.")
    assert [a.tool for a in actions[:5]] == ["skip", "press_key", "skip", "press_key", "skip"]
    assert [a.params.get("key") for a in actions[1:4:2]] == ["Space", "Enter"]
    assert len(modele.acteur) == 2 and [a.tool for a in actions[5:]] == ["sequence", "sequence"]
    assert agent.a_marche == "tap Enter" and agent.statistiques["sorties_depart21"] == 1
    assert agent.etat_semantique == "PLAYING"
    retour = jouer(agent, [TITRE]*2, debut=1.4, controles="Use the mouse.")
    assert agent.etat_semantique == "MENU"
    assert [(a.tool, a.params) for a in retour if a.tool != "skip"] == [("press_key", {"key": "Enter"})]


def test_after_the_patience_the_model_plays_the_opening_screen():
    modele = Modele(coach="STATE: menu\nSCREEN: title\nSCORE: ?\nLEARNED: nothing\nPLAN: click play")
    agent = p21.AgentPhase21(modele)
    actions = jouer(agent, [TITRE]*56, controles="Click to play.")
    clics = [a.params for a in actions if a.tool == "click"]
    assert clics[0] == {"x": 640, "y": 144} and clics[1]["y"] > clics[0]["y"]
    assert not modele.acteur[:1] or agent.modele_joue
    assert agent.modele_joue and len(modele.acteur) >= 2 and agent.statistiques["depart21"] <= 51
    assert "NOTES from your coach:\nSCREEN: title" in modele.acteur[-1]["texte"]


def test_the_coach_seeing_play_hands_a_still_first_screen_to_the_model_at_once():
    modele = Modele(lignes=["tap ArrowLeft"])
    agent = p21.AgentPhase21(modele)
    actions = jouer(agent, [TITRE]*6, controles="Arrow keys move the tile. Press R to restart.")
    assert agent.modele_joue and agent.etat_semantique == "PLAYING" and len(modele.acteur) >= 4
    assert [a.tool for a in actions[:2]] == ["skip", "press_key"] and actions[1].params == {"key": "ArrowLeft"}


def test_the_timed_part_of_a_program_runs_to_its_end():
    modele = Modele(lignes=["hold ArrowRight 600; tap Space; hold ArrowRight", "tap a", "tap b"])
    agent = agent_en_jeu(modele)
    actions = jouer(agent, [jeu_mobile(i) for i in range(8)], debut=4.)
    outils = [a.tool for a in actions]
    # 0.75 s of timed inputs; the next reply is asked one reply time before their end, not sooner
    assert outils[:4] == ["sequence", "skip", "skip", "press_key"] and actions[3].params == {"key": "a"}
    assert agent.statistiques["engages21"] == 2 and len(modele.acteur) == 6
    # a new scene cuts the wait: the program was written for another screen
    modele = Modele(lignes=["hold ArrowRight 1500; hold ArrowRight", "tap a"])
    agent = agent_en_jeu(modele)
    actions = jouer(agent, [jeu_mobile(0), jeu_mobile(1), TITRE], debut=4.)
    assert [a.tool for a in actions] == ["sequence", "skip", "press_key"]


def test_a_frozen_screen_gets_warnings_then_probes_and_what_did_nothing_is_named():
    modele = Modele(lignes=["tap x"])
    agent = agent_en_jeu(modele)
    actions = jouer(agent, [JEU]*16, debut=4.)
    assert agent.fige >= p21.SONDER21 and agent.statistiques["sondes21"] >= 3
    textes = [a.meta["phase21"] for a in actions]
    assert "sonde: click 500 500" in textes and "sonde: tap Enter" in textes
    dernier = modele.acteur[-1]
    assert "The screen has not changed for" in dernier["texte"] and dernier["temperature"] > 0
    assert "| tap x" in dernier["texte"].split("On this screen these inputs did nothing: ")[1].splitlines()[0]
    assert "You repeated the same input 4 times" in "".join(m["texte"] for m in modele.acteur)
    assert modele.acteur[0]["temperature"] == 0


def test_an_empty_reply_replays_what_moved_the_screen_last():
    modele = Modele(lignes=["hold ArrowRight 200", "hold ArrowRight 200", "hmm, let me think"])
    agent = agent_en_jeu(modele)
    actions = jouer(agent, [jeu_mobile(i) for i in range(8)], debut=4.)
    assert agent.statistiques["repetes21"] >= 1 and agent.statistiques["vides21"] >= 1
    assert any(a.meta["phase21"] == "repete: hold ArrowRight 200" for a in actions)
    assert agent.reponses_invalides[-1] == "hmm, let me think"
    assert agent.statistiques["macros_strictes"] < agent.statistiques["reponses"]


def test_coach_notes_reach_the_actor_and_score_readings_reach_the_coach():
    modele = Modele()
    agent = agent_en_jeu(modele)
    jouer(agent, [jeu_mobile(i) for i in range(90)], debut=4.)
    assert agent.statistiques["coach_reponses"] >= 2 and agent.statistiques["coach_appliques"] >= 2
    assert "NOTES from your coach:\nSCREEN: a field\nLEARNED: right moves\nPLAN: keep right" in modele.acteur[-1]["texte"]
    assert "STATE" not in agent.notes and list(agent.lectures)[0] == (4., "12")
    assert "Score readings so far: 4s: 12, " in modele.coachs[-1]["texte"]
    assert modele.coachs[-1]["images"] == 3 and "Screenshots: 7 s ago, 2 s ago, and NOW (last)." in modele.coachs[-1]["texte"]
    ecarts = np.diff([float(c["texte"].split("Game time: ")[1].split(" s")[0]) for c in modele.coachs])
    assert (ecarts >= p21.COACH_MIN21-1).all()


def test_a_new_game_starts_clean_and_an_old_coach_reply_is_dropped():
    modele = Modele()
    agent = agent_en_jeu(modele)
    jouer(agent, [jeu_mobile(i) for i in range(6)], debut=4.)
    assert agent.notes and agent.journal
    agent.coach.boite = {"partie": agent.partie, "t": 0., "texte": "STATE: playing\nPLAN: old plan", "erreur": None,
                         "ms": 5.}
    partie = agent.partie
    agent.step(obs(JEU, 0., {}, brief="Another game."), [])
    assert agent.partie == partie+1 and "old plan" not in agent.notes and agent.statistiques["conseils_perimes"] == 1
    assert agent.index_partie == agent.partie
    assert len(agent.journal) <= 1 and agent.pas == 1 and agent.candidats == ["tap Space"]
    agent.coach.fil.join()
    agent.step(obs(JEU, 5., {"ok": True, "dropped": [{"tool": None, "code": "reload", "reason": "x"}]},
                   brief="Another game."), [])
    assert agent.partie == partie+2


def test_refused_programs_fall_back_to_plain_tools_and_errors_never_leave_step():
    modele = Modele(lignes=["hold a 100; tap b"])
    agent = agent_en_jeu(modele)
    refus = {"tool": "sequence", "ok": False, "error": "sequence.steps[0] is wrong"}
    actions = jouer(agent, [jeu_mobile(i) for i in range(8)], debut=4., retour=refus)
    assert agent.statistiques["refus"] >= 3 and not agent.sequence and actions[-1].tool == "hold_keys"
    assert "The game refused your previous input: sequence.steps[0] is wrong" in modele.acteur[-1]["texte"]
    modele.panne = True                         # the model is down: what moved the screen last plays again
    action = agent.step(obs(jeu_mobile(9), 5.8), [])
    assert action.meta["phase21"] == "repete: hold a 100; tap b" and agent.erreurs_vlm
    assert agent.statistiques["erreurs_inference"] == 1 and agent.reponses_invalides[-1] == ""
    cassee = SimpleNamespace(image=b"not a jpeg", elapsed_s=6., info={}, frames=[], last_action={})
    assert agent.step(cassee, []).tool == "skip" and agent.statistiques["decisions"] == 10
    modele = Modele(coach=TimeoutError("coach down"))
    agent = agent_en_jeu(modele)
    jouer(agent, [jeu_mobile(i) for i in range(3)], debut=4.)
    assert agent.statistiques["coach_erreurs"] == 1 and agent.notes == ""


def test_the_actor_sees_the_game_area_and_every_reply_passes_the_harness():
    page = ecran((255, 255, 255), [((400, 100, 880, 580), (30, 30, 60)), ((500, 200, 560, 260), (250, 80, 80))])
    modele = Modele(lignes=list(PROGRAMMES))
    agent = p21.AgentPhase21(modele)
    images = []
    for i in range(40):
        image = page.copy()
        ImageDraw.Draw(image).rectangle((420+10*i, 300, 470+10*i, 350), fill=(80, 250, 80))
        images.append(image)
    for action in jouer(agent, images, debut=5., controles="Mouse and keys."):
        validate(action.tool, action.params, L, H)
    assert max(modele.acteur[0]["taille"]) < 600
    assert agent.cadre.ecran is not None and 380 <= agent.pointeur[0] <= 900 and 80 <= agent.pointeur[1] <= 600


# ---- the source the notebooks carry ----

def test_the_assembled_source_runs_under_the_bench_instrumentation():
    code = code21()
    assert "from agent" not in code and "__future__" not in code
    espace = {}
    exec(compile(code+INSTRUMENTATION13+INSTRUMENTATION14+INSTRUMENTATION19, "bras21.py", "exec"), espace)
    agent = espace["Agent"]()
    agent.client = Modele()
    agent.coach.client = agent.client
    metas = []
    for i in range(9):
        action = agent.step(obs(jeu_mobile(i), 6+.2*i), [])
        validate(action.tool, action.params, L, H)
        metas.append(action.meta)
    banc = [m["banc_phase13"] for m in metas if "banc_phase13" in m]
    assert banc and banc[-1]["compteurs"]["decisions"] == 8 and banc[-1]["compteurs"]["reponses"] >= 1
    assert banc[-1]["acteur_ms"] and banc[-1]["etats_banc19"] == {"PLAYING": 8}


def test_nothing_in_the_agent_names_a_game():
    source = (p21.__file__ and open(p21.__file__, encoding="utf8").read()).lower()
    for nom in (*PUBLICS, *INEDITS, "game_id"):
        assert nom not in source, nom


@avec_source
def test_the_qualification_notebook_serves_the_phase_21_source_and_fits_a_push(tmp_path):
    e = preparer_qualification21(SOURCE, tmp_path, "test", racine=Path.cwd())
    meta = json.loads((tmp_path/"kernel-metadata.json").read_text())
    fichier = tmp_path/meta["code_file"]
    nb = json.loads(fichier.read_text())
    assert [c["id"] for c in nb["cells"]] == ["phase19-chrono", "phase20-prechauffe", "gga-setup", "gga-phase19"]
    assert meta["is_private"] and not meta["enable_internet"] and fichier.stat().st_size < 550_000
    assert e["bras"] == {"21": empreinte20(code21())}
    appel = "import base64, hashlib, zlib\n"+nb["cells"][-1]["source"].rpartition("import base64, hashlib, zlib\n")[2]
    vu = {}
    exec(compile(appel, "appel", "exec"), {"campagne19": lambda *a, **k: vu.update(a=a, k=k), "Path": Path, "debut19": 0.})
    assert vu["a"][2] == {"21": code21()} and vu["a"][1] == e["bras"] and vu["k"] == {"phase": "21"}
    assert vu["a"][5] == "qualification"
