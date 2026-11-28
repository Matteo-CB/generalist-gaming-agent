"""Regression tests for the Phase 17C corrections.

Each test first reproduces the defect on the Phase 17B code, then checks the corrected behaviour.
Time budgets use injected clocks, so the results do not depend on the speed of the test machine.
"""
import ast
import hashlib
import inspect
import json
import os
import sys
import types
from concurrent.futures import Future
from contextlib import contextmanager
from itertools import count

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
from gga.protocol import NOTICES, Observation, tools, validate

import agent.phase16a as phase16a
import agent.phase16b as phase16b
import agent.sandbox16 as sandbox16
import evaluation.phase15a_gpu as phase15a_gpu
import evaluation.phase17c_gpu as gpu17c
from agent.autopilot15 import Geometrie15, Programme15
from agent.phase14b import compiler14b
from agent.phase15b import Capture15B
from agent.phase16a import capacites16a, jpeg_block16
from agent.phase16b import compile_pilot16b
from agent.phase17 import ACTEUR17, Pilot17, executed_direction17, synthese17
from agent.phase17b import AgentPhase17B, Architecte17B
from agent.phase17c import (
    ACTEUR17C, AgentPhase17C, Architecte17C, Cancelled17C, Capture17C, Lease17C, Menu17C, Pilot17C,
    compile_pilot17c, lag17c, schema17c, synthese17c,
)
from agent.protocole import Action
from agent.sandbox16 import Handoff16, Sandbox16, SandboxError16
from agent.sandbox17c import Budget17C, Sandbox17C
from agent.vision16 import cv2
from agent.vision17 import Template17, intercept17
from agent.vision17c import GLOBAL17C, Template17C, intercept17c, view17c
from notebooks.generer_phase14b import agent_phase14b_code
from notebooks.generer_phase15a import REF15
from notebooks.generer_phase17c import MODULES17C, code17c
from outils.phase14_gpu import inkling14
from tests.test_phase15b import FOND, VERT, frame, table
from tests.test_phase16a import jpeg


VIEW = (800, 600)
ARROWS = "Use the arrow keys."
CLICK = "Left-click a block to dig it. Arrow keys scroll."


def scene(x=None, level=30):
    image = np.full((200, 320, 3), level, np.uint8)
    if x is not None:
        image[60:140, x:x+80] = 230
    return jpeg(image)


def observation(t=0., image=None, controls=ARROWS, **options):
    info = {"controls": controls, "description": "", "width": VIEW[0], "height": VIEW[1]}
    return Observation(scene() if image is None else image, t, info, **options)


def stepping(step):
    ticks = count()
    return lambda: next(ticks)*step


class StubPilot:
    """A controller double: fixed plans, the attributes read by the live loop."""
    def __init__(self, *plans, profile=None):
        self.profile = profile or Programme15("reflex_action", "C0", (), (), (), ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"))
        self.plans = list(plans)
        self.progress = None
        self.acked = False
        self.resets = 0

    def plan(self, rgb, t, *, intermediate=None):
        return self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]

    def reset_map(self):
        self.resets += 1


@pytest.fixture(autouse=True)
def frozen_sandbox_clock(monkeypatch):
    monkeypatch.setattr(sandbox16, "perf_counter", lambda: 0.)


@pytest.fixture
def make():
    created = []

    def build(kind, controls=ARROWS, backend=None, architect=None):
        a = kind(backend or (lambda *args, **kwargs: ("", 0, 0, "stop")), architect)
        created.append(a)
        a.index_partie = 1
        a._init13b(observation(controls=controls), tools(*VIEW))
        return a

    yield build
    for a in created:
        a.fermer11()


def sse(*fragments):
    def event(content):
        return ("data: "+json.dumps({"choices": [{"delta": {"content": content}}]})+"\n").encode()

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __iter__(self):
            for fragment in fragments:
                yield event(fragment)
                yield b"\n"
            yield b"data: [DONE]\n"
            yield b"\n"
    return Stream()


# ---- Bloc A : acteur et vision ------------------------------------------------------------------------

def test_defaut01_un_clic_sans_effet_ne_censure_plus_la_reponse(make):
    plan = ["c505,405"]
    view = Image.new("L", (64, 40))
    for kind in (AgentPhase17B, AgentPhase17C):
        a = make(kind, CLICK)
        action = compiler14b(plan, a.cap, a.ops12, *VIEW)
        a.dernier_temps = 1.
        a.menu14b.enregistrer(plan, (505, 405), view, 0.)
        a.menu14b.measure(.5, 0.)
        a.menu14b.observer(view, 0., .5)
        result = a._macro_applicable13b(action, plan, 0.)
        if kind is AgentPhase17B:
            assert result.meta["phase"] == "veto_clic14b" and a.statistiques["veto_clic14b"] == 1
        else:
            assert result is action and not a.menu14b.veto.points and not a.statistiques["veto_clic14b"]
            assert "AVOID_NOW: click sectors" not in a._prompts13b(observation(1., controls=CLICK))[1]


def test_defaut02_un_seul_playbook_et_un_seul_bloc_de_controles(make):
    image = Image.new("RGB", (64, 40))
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    for a in (before, after):
        a._prompts13b(observation())
        a.playbook = "STRATEGY: dig east"
        a.controles_verifies13b = "ArrowUp 1.2% visual change"
    stable, dynamic = before._prompts13b(observation())
    messages = before._actor_messages16(image, dynamic, stable, "SYS")
    old = messages[0]["content"]+messages[1]["content"][0]["text"]
    assert old.count("Playbook:") == 2 and old.count("VERIFIED_CONTROLS:") == 2 and "read the scene" in old
    stable, dynamic = after._prompts13b(observation())
    messages = after._actor_messages16(image, dynamic, stable, "SYS")
    new = messages[0]["content"]+messages[1]["content"][0]["text"]
    assert new.count("Playbook:") == 1 and new.count("VERIFIED_CONTROLS:") == 1
    assert "dig east" in new and "ArrowUp 1.2%" in new and "read the scene" not in new
    assert messages[0]["content"] == "SYS" and not after.statistiques["prompt_double17c"]
    after._actor_messages16(image, dynamic+"\nPlaybook: stale", stable, "SYS")
    assert after.statistiques["prompt_double17c"] == 1


def test_defaut03_image_nette_curseur_contraste_et_trainees(make):
    source = jpeg(np.full((1000, 1600, 3), 128, np.uint8))
    assert view17c(source, False, None, (1600, 1000), 576).size == (576, 360)
    assert view17c(jpeg(np.full((300, 480, 3), 128, np.uint8)), False, None, (480, 300), 576).size == (480, 300)
    pointed = view17c(source, True, (800, 500), (1600, 1000), 640)
    x, y = round(800*639/1599), round(500*399/999)
    assert pointed.size == (640, 400) and min(pointed.getpixel((x-6, y))) > 215
    assert max(pointed.getpixel((x-6, y-2))) < 40 or max(pointed.getpixel((x-6, y+2))) < 40
    keys, pointer = make(AgentPhase17C), make(AgentPhase17C, CLICK)
    assert make(AgentPhase17B)._actor_scale16() == 448
    assert keys._actor_scale16()[0] == 576 and pointer._actor_scale16()[0] == 640
    keys.menu14b.still_since, keys.menu14b.still_count, keys.observed_at17b = 0., 3, .6
    assert keys._actor_scale16()[0] == 896
    keys.menu14b.still_since, keys.observed_at17b, keys.scene_state16 = 28., 30.5, "PLAYING"
    assert keys._actor_scale16()[0] == 576
    keys.scene_state16 = "GAME_OVER"
    assert keys._actor_scale16()[0] == 896
    image = Image.new("RGB", (64, 40))
    stable = "VERIFIED_CONTROLS: unknown\nPlaybook: read the scene"
    assert keys._actor_messages16(image, "d", stable, "S")[1]["content"][1] == jpeg_block16(image, 83)
    assert make(AgentPhase17B)._actor_messages16(image, "d", stable, "S")[1]["content"][1] == jpeg_block16(image, 75)
    trail = []
    for column in (10, 20, 30):
        mini = np.zeros((40, 64), np.uint8)
        mini[15:21, column:column+6] = 255
        trail.append(mini)
    plain = np.asarray(pointer._actor_image16(source, (800, 500), (1600, 1000), True, (640, ())))
    traced = np.asarray(pointer._actor_image16(source, (800, 500), (1600, 1000), True, (640, tuple(trail))))
    assert plain.shape == traced.shape and (plain != traced).any()
    static = np.asarray(pointer._actor_image16(source, (800, 500), (1600, 1000), True, (896, tuple(trail))))
    assert (static == np.asarray(view17c(source, True, (800, 500), (1600, 1000), 896))).all()


def test_defaut04_et_19_flux_acteur_sans_movers_see_42_et_96_tokens(make, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("optical flow was built for an actor request")
    monkeypatch.setattr("agent.phase17.Flow17", forbidden)
    monkeypatch.setattr("agent.phase17.telemetry17", forbidden)
    see = "avatar left of gate, goal far right"
    assert 24 < len(see) <= 42
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    reply = json.dumps({"plan": ["wait"], "see": see})
    assert before._lire_plan_acteur13b(reply, "stop") == ("", [])
    assert after._lire_plan_acteur13b(reply, "stop") == (see, ["wait"])
    assert after._lire_plan_acteur13b(json.dumps({"plan": ["wait"], "see": "x"*43}), "stop") == ("", [])
    assert "MOVERS" in ACTEUR17 and "MOVERS" not in ACTEUR17C and "at most 42 characters" in ACTEUR17C
    assert schema17c(after.cap, after.ops12)["json_schema"]["schema"]["properties"]["see"]["maxLength"] == 42
    assert after.schema13b["json_schema"]["schema"]["properties"]["see"]["maxLength"] == 42
    assert list(after.schema13b["json_schema"]["schema"]["properties"]) == ["plan", "see"]
    sent = []

    def opened(request, timeout):
        sent.append(json.loads(request.data))
        return sse('{"plan":["ArrowRight"]', ',"see":'+json.dumps(see)+'}')
    after.vlm = types.SimpleNamespace(url="http://127.0.0.1:19010/v1/chat/completions",
                                      opener=types.SimpleNamespace(open=opened))
    after.playbook = "STRATEGY: keep right"
    stable, dynamic = after._prompts13b(observation())
    signal, metrics = Future(), []
    after._stream16(signal, scene(100), None, VIEW, False, dynamic, stable, "SYS", after.schema13b,
                    large=after._actor_scale16(), measurements=metrics)
    assert json.loads(signal.result()[0]) == {"plan": ["ArrowRight"], "see": ""}
    assert metrics[0]["strict_complet"] and metrics[0]["see"] == see and metrics[0]["image_px"] == 320
    text = sent[0]["messages"][1]["content"][0]["text"]
    assert sent[0]["max_tokens"] == 96 and sent[0]["messages"][0]["content"] == "SYS"
    assert "MOVERS" not in text and text.count("Playbook:") == 1 and "keep right" in text
    assert phase16a.AgentPhase16A.actor_max_tokens16 == 64
    after.sse14.append(metrics[0])
    assert "LAST_SEEN: "+see in after._prompts13b(observation())[1]


def test_defaut05_le_maintien_ne_concerne_que_les_appuis_continus(make):
    before, after = make(AgentPhase17B, CLICK), make(AgentPhase17C, CLICK)
    for plan in (["c505,405"], ["ArrowUp", "ArrowUp"], ["r505,405"]):
        for a in (before, after):
            action = compiler14b(plan, a.cap, a.ops12, *VIEW)
            a.dernier_plan14b = tuple(plan)
            result = a._macro_applicable13b(action, plan, .2)
            if a is before:
                assert result.meta["phase"] == "maintien14b"
            else:
                assert result is action
    for plan in (["ArrowRight"], ["ArrowRight+h505,405"]):
        action = compiler14b(plan, after.cap, after.ops12, *VIEW)
        after.dernier_plan14b = tuple(plan)
        assert after._macro_applicable13b(action, plan, .2).meta["phase"] == "maintien14b"
        assert after._macro_applicable13b(action, plan, 0.) is action


# ---- Bloc B : coach, cycle de vie, relances -----------------------------------------------------------

def test_defaut06_coach_sur_huit_secondes_cadence_et_etat(make, monkeypatch):
    before, after = make(AgentPhase17B, CLICK), make(AgentPhase17C, CLICK)
    assert AgentPhase17B.coach_interval16b == 25. and 12. <= AgentPhase17C.coach_interval16b <= 15.
    for a in (before, after):
        a.dernier_plan14b = ("c505,405",)
    assert not before._coach_has_coverage16b(0.) and after._coach_has_coverage16b(0.)
    after.dernier_plan14b = ("ArrowRight",)
    assert not after._coach_has_coverage16b(.2) and after._coach_has_coverage16b(.6)
    after.dernier_plan14b = ("c505,405",)
    history = [(round(.45*i, 2), bytes([i])) for i in range(45)]
    after.memoire13b.extend(history)
    calls = []
    monkeypatch.setattr(after.coach_pool, "submit", lambda function, *args: calls.append(args) or Future())
    now = observation(20.25, controls=CLICK)
    after.next_coach16 = 13.
    assert after._coach13b(now, 20.25, 20.25, 0.)
    views = calls[0][1]
    kept = {payload: t for t, payload in after.memoire13b}
    assert [kept[v] for v in views[:2]] == [12.15, 17.1] and views[2] == now.image
    assert after.next_coach16 == pytest.approx(33.25) and after.statistiques["coach_demandes"] == 1
    after.coach_venir = None
    assert not after._coach13b(now, 24., 24., 0.)
    after.menu14b.still_since = 19.
    assert after._coach13b(now, 24.3, 24.3, 0.) and after.stuck_coached17c
    after.coach_venir = None
    assert not after._coach13b(now, 29., 29., 0.)
    for a in (before, after):
        verdict = Future()
        verdict.set_result(("STATE: GAME_OVER\nMECHANICS: dig\nSTRATEGY: go east\nAVOID: lava", 0, 0, "stop", 5.))
        a.scene_state16, a.dernier_temps = "PLAYING", 30.
        a.evo16.started = 1.
        a.coach_venir = (a.index_partie, 0., verdict)
        a._recevoir_coach12(1.)
    assert before.scene_state16 == "PLAYING" and before.evo16.deaths == 0
    assert after.scene_state16 == "GAME_OVER" and after.etat_semantique == "GAME_OVER" and after.evo16.deaths == 1


def test_defaut07_game_over_fiable_depuis_le_see_complet(make):
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    frames = [(1., 100), (1.2, 110), (1.4, 120), (1.6, 120), (1.8, 120), (2., 120)]
    for a in (before, after):
        for t, x in frames:
            if t == 1.4:
                a.sse14.append({"see": "game over, retry below", "plan": ["wait"], "early": True,
                                "tokens_cache": 0, "tokens_prompt": 10})
            a._observe16(observation(t, scene(x)), t)
            if t == 1.2:
                assert a.scene_state16 == "PLAYING" and a.evo16.started is not None
    assert before.scene_state16 == "PLAYING" and before.evo16.deaths == 0
    assert after.scene_state16 == "GAME_OVER" and after.evo16.deaths == 1
    assert after.see_exemples[-1]["see"] == "game over, retry below"
    assert after.statistiques["acteur_tokens_prompt"] == 10
    # An animated end screen keeps the state. A fresh ordinary see with motion ends it.
    after._observe16(observation(2.2, scene(130)), 2.2)
    assert after.scene_state16 == "GAME_OVER" and after.revived17c
    for t in (5., 5.2):
        after._observe16(observation(t, scene(130)), t)
    assert after.scene_state16 == "GAME_OVER"
    # The reply may land on a still tick of a turn-based scene: the earlier change is remembered.
    after.sse14.append({"see": "avatar left, goal right", "plan": ["ArrowRight"]})
    after._observe16(observation(5.4, scene(130)), 5.4)
    assert after.scene_state16 == "PLAYING" and after.delta16 == 0.
    frozen = make(AgentPhase17C)
    frozen.evo16.started, frozen.scene_state16 = 0., "PLAYING"
    frozen.over_hint17c, frozen.over_streak17c = 1., 2
    frozen._observe16(observation(1., scene(100)), 1.)
    assert frozen.scene_state16 == "GAME_OVER"
    frozen.sse14.append({"see": "avatar left, goal right", "plan": ["ArrowRight"]})
    frozen._observe16(observation(6., scene(100)), 6.)
    assert frozen.scene_state16 == "GAME_OVER"          # nothing moved since the end screen
    moving = make(AgentPhase17C)
    for i, text in enumerate(("you lost, game over", "game over screen")):
        moving.evo16.started = 0.
        moving.scene_state16 = "PLAYING"
        moving.sse14.append({"see": text, "plan": ["wait"]})
        moving._observe16(observation(3.+.2*i, scene(100+10*i)), 3.+.2*i)
    assert moving.scene_state16 == "GAME_OVER"
    # A fixed, contrasted game screen after a transition is not a menu without a semantic hint.
    quiet = make(AgentPhase17C)
    quiet.decision16.active = True
    quiet._scene17c(3.)
    assert quiet.scene_state16 == "UNKNOWN"
    menu = make(AgentPhase17C)
    menu.sse14.append({"see": "main menu, play button", "plan": ["wait"]})
    for i in range(4):
        menu._observe16(observation(.2*i, scene(100)), .2*i)
    assert menu.scene_state16 == "MENU"
    menu._observe16(observation(1., scene(110)), 1.)
    assert menu.scene_state16 == "MENU"
    menu._observe16(observation(5., scene(120)), 5.)
    assert menu.scene_state16 == "PLAYING"


def test_defaut08_une_seule_mesure_et_tampons_a_jour_sous_autopilot(make):
    menu = Menu17C()
    menu.measure(1., 0.)
    menu.observer(None, .5, 1.)
    assert list(menu.mouvements) == [0.] and menu.derniere_activite == 0.
    menu.measure(1.2, .3)
    menu.observer(None, 0., 1.2)
    assert menu.mouvements[-1] == .3 and menu.derniere_activite == 1.2 and menu.still_since is None
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    for a in (before, after):
        a.scene_state16 = "PLAYING"
        a.pilot16 = StubPilot((("ArrowRight",), {"anchor": True}))
        for i in range(4):
            t = 10+.5*i
            obs = observation(t, scene(100+10*i))
            a._observe16(obs, t)
            action = a._live16(obs, t, VIEW)
            assert action.meta["phase"] == "autopilot16"
    assert not before.memoire13b and not before.frames14b
    assert len(after.memoire13b) == 4 and len(after.frames14b) == 3 and after.precedent_visuel is not None
    obs = observation(11.5, scene(130))
    after._observer13b(obs, 11.5)
    assert len(after.memoire13b) == 4 and len(after.mouvements) == 3


def test_defaut09_la_relance_retombe_sur_les_touches_du_brief(make):
    controls = "Press Enter to start, and again after a crash. Use the arrow keys."
    before, after = make(AgentPhase17B, controls), make(AgentPhase17C, controls)
    for a in (before, after):
        assert a.relance13b == ("Enter",) and a.menu14b.start_macro14b is None
        a.etat_semantique, a.dernier_changement13b = "GAME_OVER", 0.
    assert before._proposer_relance13b(10., *VIEW, 0.) is None
    action = after._proposer_relance13b(10., *VIEW, 0.)
    assert action.tool == "sequence" and ["Enter"] in [s["keys"] for s in action.params["steps"]]
    validate(action.tool, action.params, *VIEW)
    assert after._proposer_relance13b(12., *VIEW, 0.) is None
    after.menu14b.start_macro14b = ("ArrowUp",)
    after.menu14b.still_since = 10.
    after.derniere_relance13b = 0.
    action = after._proposer_relance13b(20., *VIEW, 0.)
    assert action is not None and after.statistiques["relances_menu14b"] == 1


def test_defaut10_deblocage_leger_apres_quatre_secondes_figees(make):
    controls = "Press Enter to restart. Use the arrow keys."
    before, after = make(AgentPhase17B, controls), make(AgentPhase17C, controls)
    for a in (before, after):
        a.etat_semantique, a.immo = "PLAYING", 5
        a.menu14b.still_since = 5.
        a.statistiques["macros_emises"] = 4
    assert before._proposer_relance13b(9.5, *VIEW, 0.) is None
    # A still screen alone is normal in a turn-based scene: no restart key without a stuck review.
    assert after._proposer_relance13b(9.5, *VIEW, 0.) is None
    after.stuck_coached17c = True
    assert after._proposer_relance13b(8.5, *VIEW, 0.) is None
    assert after._proposer_relance13b(9.5, *VIEW, .3) is None
    after.freeze_base17c = 2
    assert after._proposer_relance13b(9.5, *VIEW, 0.) is None          # too few ignored inputs
    after.freeze_base17c = 0
    after.coach_venir = (1, 0., Future())
    assert after._proposer_relance13b(9.5, *VIEW, 0.) is None          # the review is still running
    after.coach_venir = None
    after.playing_verdict17c = 6.
    assert after._proposer_relance13b(9.5, *VIEW, 0.) is None          # the review saw active play
    after.playing_verdict17c = 2.
    action = after._proposer_relance13b(9.5, *VIEW, 0.)
    assert action.meta["phase"] == "unstick11" and action.params["steps"][0]["keys"] == ["Enter"]
    validate(action.tool, action.params, *VIEW)
    assert after._proposer_relance13b(10., *VIEW, 0.) is None
    verdict = Future()
    verdict.set_result(("STATE: PLAYING\nMECHANICS: steps\nSTRATEGY: go\nAVOID: walls", 0, 0, "stop", 5.))
    after.coach_venir, after.dernier_temps = (after.index_partie, 0., verdict), 14.
    after._recevoir_coach12(1.)
    assert after.playing_verdict17c == 14. and after._proposer_relance13b(15., *VIEW, 0.) is None
    scroller = make(AgentPhase17C, CLICK)
    assert set(scroller.touches_vue12) == {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"}
    assert not make(AgentPhase17B, CLICK).touches_vue12
    scroller.sse14.append({"see": "dirt blocked, cannot dig"})
    scroller.dernier_temps = 10.
    plan, action = scroller._compiler_plan_acteur13b(["c50,40"], *VIEW, ())
    assert action.meta["phase"] == "clic14b"
    scroller.menu14b.still_since = 5.
    plan, action = scroller._compiler_plan_acteur13b(["c50,40"], *VIEW, ())
    assert action.meta["phase"] == "reprise_vue12" and scroller.statistiques["reprises_vue"] == 1
    validate(action.tool, action.params, *VIEW)


# ---- Bloc C : AutoPILOT, sandbox, BFS, vision de synthèse ---------------------------------------------

LOOPS = "def step(frame, api, mem):\n    n = 0\n    for i in range(40):\n        for j in range(4):\n            n += 1\n    return 'ArrowUp'"


def reactive_architect(kind):
    class Scripted(kind):
        def prepare(self, images, clusters, *rest):
            avatar = min(clusters, key=lambda c: sum(abs(a-b) for a, b in zip(c.rgb_median, VERT)))
            source = ("def step(frame, api, mem):\n    p = api.find_template()\n"
                      "    return 'ArrowLeft' if p[0] > 100 else 'ArrowRight'")
            return lambda *retry: json.dumps({"mode": "python", "avatar_id": avatar.identifiant, "source": source})
    return Scripted()


def test_defaut11_et_29_les_cinq_plafonds_cpu(make, monkeypatch):
    # 1. Step fuel.
    with pytest.raises(SandboxError16, match="budget"):
        Sandbox16(LOOPS).run({}, {}, {})
    assert Sandbox17C(LOOPS).run({}, {}, {}, budget_ms=25.)[0] == "ArrowUp"
    # 2. Time budget of the pilot and its hidden cap in the interpreter.
    assert (Pilot17.budget_live_ms, Pilot17.budget_dry_ms) == (4., 8.)
    assert (Pilot17C.budget_live_ms, Pilot17C.budget_dry_ms) == (25., 35.)
    assert Sandbox16.budget_cap_ms == 8. and Sandbox17C.budget_cap_ms >= Pilot17C.budget_dry_ms
    ticks = iter([0.]+[.010]*400)
    monkeypatch.setattr(sandbox16, "perf_counter", lambda: next(ticks))
    with pytest.raises(SandboxError16, match="budget"):
        Sandbox16("def step(frame, api, mem):\n    return 'ArrowUp'").run({}, {}, {}, budget_ms=25.)
    ticks = iter([0.]+[.010]*400)
    assert Sandbox17C("def step(frame, api, mem):\n    return 'ArrowUp'").run({}, {}, {}, budget_ms=25.)[0] == "ArrowUp"
    ticks = iter([0.]+[.030]*400)
    with pytest.raises(Budget17C):
        Sandbox17C("def step(frame, api, mem):\n    return 'ArrowUp'").run({}, {}, {}, budget_ms=25.)
    monkeypatch.setattr(sandbox16, "perf_counter", lambda: 0.)
    # 3. Validation limit: six milliseconds per held-out frame.
    cap, ops = capacites16a(ARROWS, "", tools(*VIEW))
    fit = tuple(jpeg(frame(x)) for x in (60, 80, 100))
    holdout = tuple(jpeg(frame(x)) for x in (88, 92, 96, 100, 104, 108, 112))
    monkeypatch.setattr(phase16a, "perf_counter", stepping(.006))
    pilot, trials, _ = synthese17(reactive_architect(Architecte17B), fit, holdout, (), (), cap, ops, VIEW, "Test")
    assert pilot is None and "maximum 6.00 ms" in trials[-1]["diagnostic"]
    assert trials[-1]["ancrages"] == 7 and trials[-1]["actions_distinctes"] == 2
    pilot, trials, _ = synthese17c(reactive_architect(Architecte17C), fit, holdout, (), (), cap, ops, VIEW, "Test")
    assert isinstance(pilot, Pilot17C) and trials[-1]["valide"] and isinstance(pilot.profile[1], Sandbox17C)
    monkeypatch.setattr(phase16a, "perf_counter", stepping(.026))
    assert synthese17c(reactive_architect(Architecte17C), fit, holdout, (), (), cap, ops, VIEW, "Test")[0] is None
    # 4. Live ejection: one cold tick is tolerated, three slow ticks in a row are not.
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    for a in (before, after):
        a.scene_state16 = "PLAYING"
        a.pilot16 = StubPilot((("ArrowRight",), {"anchor": True}))
    monkeypatch.setattr(phase16b, "perf_counter", stepping(.009))
    with pytest.raises(Handoff16, match="budget"):
        before._live16(observation(10.), 10., VIEW)
    durations = iter([.040, .040, .001, .040, .040, .040])
    clock = {"now": 0., "calls": 0}

    def tick():
        clock["calls"] += 1
        if clock["calls"] % 2 == 0:
            clock["now"] += next(durations)
        return clock["now"]
    after.clock17c = tick
    for i in range(5):
        assert after._live16(observation(10+.2*i), 10+.2*i, VIEW).meta["phase"] == "autopilot16"
    assert after.budget_strikes17c == 2 and after.latences15[0] == pytest.approx(40.)
    with pytest.raises(Handoff16, match="budget"):
        after._live16(observation(11.), 11., VIEW)


@pytest.mark.parametrize("source,expected,old", [
    ("def step(frame, api, mem):\n    xs = [o[0] for o in api.color_blobs('C1') if o[1] > 3]\n    return str(len(xs))", "2", "ListComp"),
    ("def step(frame, api, mem):\n    try:\n        key = api.grid_bfs(['C9'], [])\n    except Exception:\n        key = None\n    return key[0] if key else 'ArrowDown'", "ArrowDown", "Try"),
    ("def step(frame, api, mem):\n    return str(17 // 5)", "3", "FloorDiv"),
    ("def step(frame, api, mem):\n    xs = (1, 2, 3, 4)\n    return str(len(xs[1:3]) + xs[-1])", "6", "Slice"),
])
def test_defaut12_syntaxes_idiomatiques(source, expected, old):
    def missing(goals, walls):
        raise KeyError("unknown cluster")
    api = {"color_blobs": lambda ident: ((1., 2.), (5., 6.), (7., 8.)), "grid_bfs": missing}
    with pytest.raises(SandboxError16, match="Forbidden syntax: "+old):
        Sandbox16(source)
    assert Sandbox17C(source).run({}, api, {}, budget_ms=25.)[0] == expected


def test_defaut12_bornes_du_sandbox():
    api = {"dhash_loop": lambda: False}
    calls = "def step(frame, api, mem):\n    for i in range({}):\n        api.dhash_loop()\n    return 'ArrowUp'"
    with pytest.raises(SandboxError16, match="API call limit"):
        Sandbox16(calls.format(6)).run({}, api, {})
    assert Sandbox17C(calls.format(16)).run({}, api, {}, budget_ms=25.)[0] == "ArrowUp"
    with pytest.raises(SandboxError16, match="API call limit"):
        Sandbox17C(calls.format(17)).run({}, api, {}, budget_ms=25.)
    wide = "def step(frame, api, mem):\n    xs = [i for i in range({})]\n    return str(len(xs))"
    assert Sandbox17C(wide.format(64)).run({}, {}, {}, budget_ms=25.)[0] == "64"
    with pytest.raises(SandboxError16):
        Sandbox17C("def step(frame, api, mem):\n    xs = [i for i in range(64)]\n    xs.append(1)\n    return 'a'").run({}, {}, {}, budget_ms=25.)
    best = ("def step(frame, api, mem):\n    best = float('inf')\n    low = -best\n    for d in (4.0, 2.5, 9.0):\n"
            "        if d < best:\n            best = d\n    return str(best) if low < 0 else 'x'")
    assert Sandbox17C(best).run({}, {}, {}, budget_ms=25.)[0] == "2.5"
    with pytest.raises(SandboxError16, match="Numeric limit"):
        Sandbox17C("def step(frame, api, mem):\n    return [float('inf')]").run({}, {}, {}, budget_ms=25.)
    with pytest.raises(SandboxError16, match="Numeric limit"):
        Sandbox17C("def step(frame, api, mem):\n    mem['d'] = float('inf')\n    return 'a'").run({}, {}, {}, budget_ms=25.)
    for forbidden in ("def step(frame, api, mem):\n    f = lambda o: o\n    return 'a'",
                      "def step(frame, api, mem):\n    return min((2, 1), key=abs)",
                      "def step(frame, api, mem):\n    try:\n        return 'a'\n    finally:\n        pass",
                      "def step(frame, api, mem):\n    try:\n        return 'a'\n    except OSError:\n        pass",
                      "def step(frame, api, mem):\n    while True:\n        pass"):
        with pytest.raises(SandboxError16):
            Sandbox17C(forbidden)
    # Cycle 1 trace: the architect compares rows by identity to skip the avatar.
    same = ("def step(frame, api, mem):\n    rows = api.color_blobs('C1')\n    me = rows[0]\n    kept = []\n"
            "    for o in rows:\n        if o is me:\n            continue\n        if o is not me:\n"
            "            kept.append(o)\n    return str(len(kept))")
    blobs = {"color_blobs": lambda ident: ((1., 2.), (5., 6.), (7., 8.))}
    with pytest.raises(SandboxError16, match="Identity checks require None"):
        Sandbox16(same).run({}, blobs, {})
    assert Sandbox17C(same).run({}, blobs, {}, budget_ms=25.)[0] == "2"
    # A try block never hides the budget or a requested hand-off.
    greedy = "def step(frame, api, mem):\n    try:\n        for i in range(64):\n            for j in range(64):\n                n = 1\n    except Exception:\n        return 'ArrowUp'\n    return 'ArrowDown'"
    with pytest.raises(Budget17C):
        Sandbox17C(greedy).run({}, {}, {}, budget_ms=25.)
    with pytest.raises(Handoff16):
        Sandbox17C("def step(frame, api, mem):\n    try:\n        api.handoff('x')\n    except Exception:\n        return 'a'").run({}, {}, {}, budget_ms=25.)


def pilots(source, geometry=None):
    cap, _ = capacites16a(ARROWS, "", tools(*VIEW))
    scene_ = {"camera_centered": False}
    return (Pilot17(("C0", Sandbox16(source)), table(), geometry, scene_, frame(), cap=cap),
            Pilot17C(("C0", Sandbox17C(source)), table(), geometry, scene_, frame(), cap=cap))


def test_defaut13_contrats_api_et_prompt(make):
    old, new = pilots("def step(frame, api, mem):\n    return ['ArrowUp', 'ArrowDown']")
    assert new.plan(frame(), 0.)[0] == ("ArrowUp", "ArrowDown") and new.coerce(("ArrowUp",)) == ("ArrowUp",)
    for wrong in (3, {"a": 1}, ("a",)*5, ("a", 2)):
        with pytest.raises(SandboxError16, match="one to four"):
            new.coerce(wrong)
    probe = "def step(frame, api, mem):\n    mem['b'] = api.find_buttons()\n    mem['g'] = api.to_grid(112, 70)\n    return 'ArrowUp'"
    old, new = pilots(probe)
    old.plan(frame(), 0.)
    new.plan(frame(), 0.)
    assert old.memory["b"] and all(type(b) is str for b in old.memory["b"])
    assert new.memory["b"] and all(type(b) is tuple and len(b) == 2 for b in new.memory["b"])
    assert all(0 <= x < 224 and 0 <= y < 140 for x, y in new.memory["b"]) and new.memory["g"] == "50,50"
    with pytest.raises(SandboxError16, match="Unpacking"):
        pilots("def step(frame, api, mem):\n    gx, gy = api.to_grid(10, 10)\n    return 'ArrowUp'")[1].plan(frame(), 0.)
    # Cycle 1 trace: points and object rows given to grid_bfs silently became an aimless exploration.
    geometry = Geometrie15((0, 0, 224, 140), (12, 12), True)
    for wrong in ("api.grid_bfs(api.find_buttons(), api.color_blobs('C1'))", "api.grid_bfs([(1.0, 2.0, 0.0, 0.0)], [])",
                  "api.grid_bfs('C3', [])"):
        old, new = pilots("def step(frame, api, mem):\n    mem['b'] = api.find_buttons()\n    return "+wrong, geometry)
        if "find_buttons" in wrong:
            assert old.plan(frame(), 0.)[1]["trajet_bfs"]
        with pytest.raises(SandboxError16, match="cluster ID strings"):
            new.plan(frame(), 0.)
    assert pilots("def step(frame, api, mem):\n    return api.grid_bfs(['C3', 'C9'], ['C1'])", geometry)[1].plan(frame(), 0.)[1]["anchor"]
    prompts = {}
    for kind in (Architecte17B, Architecte17C):
        class Recorder(kind):
            def request(self, text, images, limit, schema=None):
                prompts[kind] = (text, limit, schema)
                return ""
        for controls in (CLICK, ARROWS):
            cap, ops = capacites16a(controls, "", tools(*VIEW))
            Recorder().prepare((jpeg(frame()),), table(), cap, ops, "Brief", {"camera_centered": False}, None)("", "")
            prompts[kind, bool(ops)] = prompts[kind]
    old_text = prompts[Architecte17B, True][0]
    assert "api.find_buttons() gives XX,YY candidates" in old_text and "lambda" not in old_text
    for pointer in (True, False):
        text, limit, schema = prompts[Architecte17C, pointer]
        for wanted in ("returns one STRING 'XX,YY': concatenate it, never unpack it", "o[0]..o[7]",
                       "never o['x'] or o.get", "api.find_buttons() returns (x,y) pixel points",
                       "takes one row o of api.moving_objects()", "lambda", "no min/max(..., key=...)",
                       "plain for-loop", "Exact usage example:\ndef step(frame, api, mem):"):
            assert wanted in text
        for gone in ("gives XX,YY candidates", "future_x,future_y rows", "provides x,y,area"):
            assert gone not in text
        example = text.split("Exact usage example:\n", 1)[1].split("\n{", 1)[0]
        ast.parse(example)
        assert ("api.to_grid(best[6], best[7])" in example) == pointer
        assert limit == 896 and schema["oneOf"][2]["properties"]["source"]["maxLength"] == 1200
        assert "never search the avatar in api.moving_objects()" in text and "never points or rows" in text
    assert prompts[Architecte17B, True][1] == 1536
    # A tile board gets the grid idiom with cluster IDs, never the reactive example.
    board = {}

    class Board(Architecte17C):
        def request(self, text, images, limit, schema=None):
            board["text"] = text
            return ""
    cap, ops = capacites16a(ARROWS, "", tools(*VIEW))
    Board().prepare((jpeg(frame()),), table(), cap, ops, "Brief", {"camera_centered": False},
                    Geometrie15((0, 0, 224, 140), (12, 12), True))("", "")
    shown = board["text"].split("Exact usage example, with the cluster IDs of your goals and walls:\n", 1)[1]
    ast.parse(shown)
    assert "api.grid_bfs(['GOAL_ID'], ['WALL_ID'])" in shown and "moving_objects" not in shown
    assert "safe_direction" in prompts[Architecte17C, False][0].split("Exact usage example:\n", 1)[1]


GRID = "def step(frame, api, mem):\n    return api.grid_bfs([], [])"


def test_defaut14_un_mur_invisible_est_appris_en_un_essai():
    geometry = Geometrie15((0, 0, 224, 140), (12, 12), True)
    old, new = pilots(GRID, geometry)
    still = frame()
    first = new.plan(still, 0.)[0]
    assert first and new.state.attente is not None
    origin, target = new.state.attente
    new.acked = True
    waited, evidence = new.plan(still, .2)
    assert waited == ("continue",) and evidence["attente"] and evidence["anchor"]
    assert not new.state.murs_observes
    replanned = new.plan(still, .4)[0]
    assert new.state.murs_observes == {target} and replanned and replanned[0] != first[0]
    # A tile that the avatar does leave is never recorded.
    moved = pilots(GRID, geometry)[1]
    key = moved.plan(still, 0.)[0][0]
    dx = {"ArrowLeft": -12, "ArrowRight": 12}.get(key, 0)
    moved.acked = True
    moved.plan(frame(60+dx) if dx else np.roll(still, 12 if key == "ArrowDown" else -12, axis=0), .2)
    assert not moved.state.murs_observes
    # Without an acknowledgement nothing is learned, and the wait stays bounded.
    silent = pilots(GRID, geometry)[1]
    for i in range(5):
        silent.plan(still, .2*i)
    assert not silent.state.murs_observes
    for i in range(4):
        old.plan(still, .2*i)
    assert not old.state.murs_observes and old.state.attente is None
    # A real step on a fixed view keeps the walls already learned.
    walled = pilots(GRID, geometry)[1]
    learnt_key = walled.plan(still, 0.)[0][0]
    walled.acked = True
    walled.plan(still, .2)
    escape = walled.plan(still, .4)[0][0]
    known = set(walled.state.murs_observes)
    assert known and escape != learnt_key
    shift = {"ArrowLeft": (-12, 0), "ArrowRight": (12, 0), "ArrowUp": (0, -12), "ArrowDown": (0, 12)}[escape]
    stepped = frame(60+shift[0]) if shift[0] else np.roll(still, shift[1], axis=0)
    walled.acked = True
    assert walled.plan(stepped, .6)[0] and walled.state.murs_observes >= known
    # Cycle 2 trace: under a scrolling view the body keeps its screen tile. A step that moved the scene
    # is not a wall, and the controller keeps moving instead of walling itself in after four taps.
    scrolling = pilots(GRID, geometry)[1]
    for i in range(8):
        view = frame()
        view[25:100, 130:137] = FOND
        view[25:100, 130-6*i:137-6*i] = (110, 130, 140)
        scrolling.acked = True
        moves, evidence = scrolling.plan(view, .2*i)
        assert moves and moves != ("continue",) and not evidence.get("attente")
        assert not scrolling.state.murs_observes
    new.reset_map()
    assert not new.state.murs_observes and not new.state.visites and new.state.attente is None
    dry = pilots(GRID, geometry)[1]
    dry.plan(still, 0., dry=True)
    assert dry.state.attente is None


def test_defaut15_absence_d_avatar_et_plan_vide_sans_course_ni_crash(make):
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    for a in (before, after):
        a.scene_state16 = "PLAYING"
        a.pilot16 = StubPilot(((), {"anchor": False}))
    assert before._live16(observation(10.), 10., VIEW) is None
    for i in range(12):
        action = after._live16(observation(10+.2*i), 10+.2*i, VIEW)
        assert action.tool == "skip" and action.meta["phase"] == "autopilot16_continuity"
    assert after.pilot16 is not None and after.idle_ticks17c == 0
    for source in ("def step(frame, api, mem):\n    return ()", "def step(frame, api, mem):\n    return None",
                   "def step(frame, api, mem):\n    return []"):
        old, new = pilots(source)
        with pytest.raises(SandboxError16, match="one to four"):
            old.plan(frame(), 0.)
        assert new.plan(frame(), 0.) == ((), {"anchor": True, "trajet_bfs": False})
    after.pilot16 = StubPilot(((), {"anchor": True}))
    for i in range(9):
        assert after._live16(observation(20+.2*i), 20+.2*i, VIEW).tool == "skip"
    with pytest.raises(Handoff16, match="vide"):
        after._live16(observation(22.), 22., VIEW)
    illegal = make(AgentPhase17C)
    illegal.scene_state16 = "PLAYING"
    illegal.pilot16 = StubPilot((("NotAKey",), {"anchor": True}))
    assert illegal._live16(observation(10.), 10., VIEW).tool == "skip" and illegal.idle_ticks17c == 1


def test_defaut16_durees_et_coordonnees_des_macros_autopilot():
    cap, ops = capacites16a(CLICK, "", tools(*VIEW))
    python = ("C0", Sandbox17C("def step(frame, api, mem):\n    return 'ArrowUp'"))
    grid = ("C0", Sandbox17C(GRID))
    assert compile_pilot16b(python, ("ArrowRight",), cap, ops, *VIEW).params["steps"][0]["duration_ms"] == 320
    for plan in (("ArrowRight",), ("up",), ("ArrowRight+h50,40",)):
        steps = compile_pilot17c(python, plan, cap, ops, *VIEW).params["steps"]
        assert len(steps) == 1 and 220 <= steps[0]["duration_ms"] <= 260
    click = compile_pilot17c(python, ("c50,40",), cap, ops, *VIEW)
    assert sum(s["duration_ms"] for s in click.params["steps"]) == 280
    assert [s.get("buttons") for s in click.params["steps"]] == [[], ["left"], []]
    assert click.params["steps"][1]["x"] == 505*799//999 and click.params["steps"][1]["y"] == 405*599//999
    tap = compile_pilot17c(grid, ("ArrowUp", "ArrowLeft"), cap, ops, *VIEW)
    assert tap.params["steps"] == [{"keys": ["ArrowUp"], "duration_ms": 90}, {"keys": [], "duration_ms": 50}]
    assert compile_pilot16b(python, ("h500,500",), cap, ops, *VIEW) is not None
    for unsafe in (("h500,500",), ("h5,7",), ("c50,4",), ("ArrowUp+ArrowUp+ArrowUp",), ("x50,50",)):
        assert compile_pilot17c(python, unsafe, cap, ops, *VIEW) is None
    assert compile_pilot17c(python, (), cap, ops, *VIEW) is None
    assert compile_pilot17c(python, ("continue",), cap, ops, *VIEW) is None
    for plan in (("ArrowRight",), ("c50,40",), ("ArrowRight+h50,40",)):
        action = compile_pilot17c(python, plan, cap, ops, *VIEW)
        validate(action.tool, action.params, *VIEW)
        assert action.meta["phase"] == "autopilot16"


def delayed_replay(lag):
    """A body that answers each command `lag` frames after its acknowledgement."""
    commands = [((1., 0.), None, None, (-1., 0.), None, None)[i % 6] for i in range(80)]
    capture, x = Capture17C(), 60
    for i in range(80):
        effective = commands[i-lag] if i >= lag else None
        if effective is not None:
            x += int(6*effective[0])
        capture.ajouter(.2*i, jpeg(frame(x)), commands[i])
    return capture


def test_defaut17_capture_purgee_et_causalite_decalee(make):
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    assert isinstance(after.collecte15b, Capture17C)
    for a in (before, after):
        a.scene_state16 = "MENU"
        for i in range(30):
            a.collecte15b.ajouter(.2*i, b"title", None)
        a._state16(6., "PLAYING")
    assert len(before.collecte15b.observations) == 30 and not after.collecte15b.observations
    after.collecte15b.ajouter(7., b"play", None)
    after._observe16(observation(7., scene(100)), 7.)
    after._observe16(observation(7.2, scene(None, 220)), 7.2)
    assert after.delta16 > .20 and not after.collecte15b.observations
    # Title and menu frames are never sampled.
    for state, expected in (("UNKNOWN", 0), ("MENU", 0), ("GAME_OVER", 0), ("PLAYING", 1)):
        fresh = make(AgentPhase17C)
        fresh.scene_state16 = state
        fresh._synth16(observation(1.), 1., VIEW)
        assert len(fresh.collecte15b.observations) == expected
    assert Capture17C().preparer() is None
    plain = Capture15B()
    replay = delayed_replay(0)
    plain.observations.extend(replay.observations)
    assert replay.preparer() == plain.preparer() == replay.preparer(0)
    assert lag17c(delayed_replay(0)) == 0 and lag17c(delayed_replay(1)) == 1 and lag17c(delayed_replay(2)) == 2
    cap, ops = capacites16a(ARROWS, "", tools(*VIEW))
    measured = {}
    for lag in (0, 1):
        architect = reactive_architect(Architecte17C)
        pilot, trials, _ = synthese17c(architect, *delayed_replay(1).preparer(lag), cap, ops, VIEW, "Test")
        measured[lag] = trials[-1].get("avatar_causal_motion")
    assert measured[0] == 0. and measured[1] >= .24


def decoy_frames():
    seen = frame(60)
    lost = frame(60)
    lost[56:63, 60:67] = FOND
    lost[100:107, 180:187] = (240, 130, 80)
    return seen, lost


@pytest.mark.skipif(cv2 is None, reason="OpenCV template search")
def test_defaut18_le_repli_plein_ecran_exige_072_et_la_couleur(monkeypatch):
    seen, lost = decoy_frames()
    old, new = pilots("def step(frame, api, mem):\n    return 'ArrowUp'")
    assert old.plan(seen, 0.)[1]["anchor"] and new.plan(seen, 0.)[1]["anchor"]
    assert np.hypot(*(np.asarray(old.locate(lost, phase16a.gray16(lost)))-(183, 103))) < 3
    assert new.locate(lost, phase16a.gray16(lost)) is None and new.template.point[0] < 100
    assert new.plan(seen, .2)[1]["anchor"]
    # A faithful full-frame match of the same colour is still followed.
    jumped = frame(180)
    assert np.hypot(*(np.asarray(new.locate(jumped, phase16a.gray16(jumped)))-(183, 59))) < 3
    # The old tracker locks its local window on scenery after one jump and never comes back.
    old, new = pilots("def step(frame, api, mem):\n    return 'ArrowUp'")
    drift = {}
    for name, pilot in (("old", old), ("new", new)):
        pilot.plan(frame(100), 0.)
        drift[name] = [pilot.locate(frame(x), phase16a.gray16(frame(x)))[0] for x in (40, 60, 80)]
    assert all(x > 120 for x in drift["old"])
    assert [round(x) for x in drift["new"]] == [43, 63, 83]
    scores = iter([.1, .1, .6, .6])
    monkeypatch.setattr(cv2, "minMaxLoc", lambda heat: (0., next(scores), (0, 0), (5, 5)))
    gray = phase16a.gray16(seen)
    assert Template17C(gray, (63, 59)).find(gray) is None and GLOBAL17C == .72
    scores = iter([.1, .1, .6, .6])
    assert Template17(gray, (63, 59)).find(gray) is not None
    scores = iter([.1, .1, .73, .2])
    wide = Template17C(gray, (63, 59))
    assert wide.find(gray) is not None and wide.fallback
    scores = iter([.1, .1, .73, .2])
    vetoed = Template17C(gray, (63, 59))
    assert vetoed.find(gray, lambda point: False) is None and vetoed.point == (63, 59) and not vetoed.fallback


# ---- Bloc D : infrastructure, concurrence, EvoTest -----------------------------------------------------

def test_defaut19_un_seul_decodage_par_tick(make, monkeypatch):
    opened = []
    original = Image.open

    def counted(source, *args, **kwargs):
        opened.append(1)
        return original(source, *args, **kwargs)
    monkeypatch.setattr(Image, "open", counted)
    counts = {}
    for kind in (AgentPhase17B, AgentPhase17C):
        a = make(kind)
        for i in range(3):
            obs = observation(1+.2*i, scene(100+10*i))
            del opened[:]
            a._observe16(obs, 1+.2*i)
            a._observer13b(obs, 1+.2*i)
            counts[kind] = len(opened)
        assert a.precedent_visuel.size == (64, 40) and a.decision16.prior.shape == (60, 96)
        assert len(a.mouvements) == 2 and a.mouvements[-1] > 0
    assert counts == {AgentPhase17B: 2, AgentPhase17C: 1}


def test_defaut20_syntheses_plafonnees_et_jamais_pendant_un_coach(make, monkeypatch):
    a = make(AgentPhase17C)
    submitted = []
    monkeypatch.setattr(a, "_submit17c", lambda kind, *args: submitted.append(kind) or Future())
    a.scene_state16 = "PLAYING"

    def ready(t):
        a.collecte15b = Capture17C()
        for i in range(70):
            a.collecte15b.ajouter(t-14+.2*i, b"f", None)
        a._synth16(observation(t), t, VIEW)

    a.coach_venir = (1, 0., Future())
    ready(30.)
    assert not submitted and a.futur15 is None
    a.coach_venir = None
    ready(30.2)
    assert submitted == ["synthese"] and a.scene_synth17c == 1
    a.futur15.set_result((None, [{"valide": False, "mode": "vlm_only", "diagnostic": "strategy", "lag": 2}], 5., None))
    ready(60.)
    stub = StubPilot((("ArrowRight",), {"anchor": True}))
    a._activate17c(stub, 61.)
    assert a.lag_frames17c == 2 and stub.confirm_ticks == 4
    a.pilot16 = None
    assert submitted == ["synthese"] and a.scene_closed17c and a.abstentions17c == 1 and a.futur15 is None
    assert a.essais17c == [{"valide": False, "mode": "vlm_only", "diagnostic": "strategy"}]
    b = make(AgentPhase17C)
    launched = []
    monkeypatch.setattr(b, "_submit17c", lambda kind, *args: launched.append(kind) or Future())
    b.scene_state16 = "PLAYING"
    for t in (30., 60., 90.):
        b.collecte15b = Capture17C()
        for i in range(70):
            b.collecte15b.ajouter(t-14+.2*i, b"f", None)
        b._synth16(observation(t), t, VIEW)
        if b.futur15 is not None:
            b.futur15.set_result((None, [{"valide": False, "diagnostic": "Unpacking"}], 5., None))
    assert launched == ["synthese", "synthese"] and b.scene_failures17c == 2 and not b._scene_open17c()
    b._synth16(observation(119.), 119., VIEW)
    assert launched == ["synthese", "synthese"]
    # A new scene reopens the quota, still under the episode cap.
    b.scene_id16 += 1
    b._synth16(observation(120.), 120., VIEW)
    assert launched == ["synthese"]*3 and b.scene_synth17c == 1 and b.scene_failures17c == 0
    b.synth_count16 = 8
    assert not b._scene_open17c()


def test_defauts21_22_25_delais_prefix_cache_et_budget_de_raisonnement(monkeypatch, tmp_path):
    assert inspect.signature(inkling14).parameters["delai"].default == 250
    assert gpu17c.INKLING_HEALTH17C == 360 and gpu17c.RAISONNEMENT17C == 256
    assert gpu17c.MTP17C == (("mtp3", 3, [1, 2, 4], ({}, 260)),)
    seen = {}

    @contextmanager
    def engine(pins, sortie, *, raisonner, delai):
        seen.update(raisonner=raisonner, delai=delai)
        yield "http://127.0.0.1:8891", {"health_s": 1.}
    with gpu17c.architecte17c({}, tmp_path, engine) as (url, info):
        assert url and info == {"health_s": 1.}
    assert seen == {"raisonner": 256, "delai": 360}

    @contextmanager
    def late(pins, sortie, **options):
        raise TimeoutError("Inkling /health")
        yield
    with gpu17c.architecte17c({}, tmp_path, late) as (url, info):
        assert url is None and info == {"erreur": "TimeoutError: Inkling /health", "mode": "vlm_seul"}
    weights = tmp_path/"Qwen3.8-27B-NVFP4"/"model.safetensors"
    weights.parent.mkdir()
    weights.touch()
    os.truncate(weights, 22568192096)
    (weights.parent/"config.json").write_text("{}")
    commands = []

    def refused(args, **options):
        commands.append([str(a) for a in args])
        raise RuntimeError("stop")
    monkeypatch.setattr(phase15a_gpu.subprocess, "Popen", refused)
    for cache in (True, False, None):
        with pytest.raises(RuntimeError, match="stop"):
            with phase15a_gpu.servir15(tmp_path, {}, tmp_path, tmp_path, parallele=True,
                                       configurations=gpu17c.MTP17C, cache_prefixe=cache):
                pass
    assert "--enable-prefix-caching" in commands[0] and "--no-enable-prefix-caching" not in commands[0]
    # Cycle 1 log: the engine caches prefixes by default, so the switch must be explicit.
    assert "--no-enable-prefix-caching" in commands[1] and "--enable-prefix-caching" not in commands[1]
    assert not [a for a in commands[2] if "prefix-caching" in a]
    graphs = json.loads(commands[1][commands[1].index("--compilation-config")+1])
    assert graphs["cudagraph_capture_sizes"] == [1, 2, 4] and "--speculative-config" in commands[1]
    forwarded = {}

    attempts = []

    @contextmanager
    def actor(racine, sortie, **options):
        forwarded.update(options)
        attempts.append(options["cache_prefixe"])
        if options["cache_prefixe"] is False and len(attempts) > 1:
            raise RuntimeError("vLLM indisponible hors ligne: unrecognized arguments")
        (tmp_path/"phase15a-vllm-mtp3.log").write_text("Graph capturing finished in 1 secs\nenable_prefix_caching=False")
        yield {"mode": "mtp3"}
    monkeypatch.setattr(gpu17c, "acteur15b", actor)
    with gpu17c.acteur17c(tmp_path, tmp_path) as info:
        assert info["cuda_graph_confirmed"] and info["cuda_graph_sizes"] == [1, 2, 4] and not info["prefix_caching"]
        assert info["prefix_switch"] == "--no-enable-prefix-caching"
    assert forwarded == {"configurations": gpu17c.MTP17C, "cache_prefixe": False}
    # An engine that refuses the switch still starts, and the report says so.
    with gpu17c.acteur17c(tmp_path, tmp_path) as info:
        assert info["prefix_switch"].startswith("refused: vLLM indisponible") and attempts == [False, False, None]
    assert (Architecte17B.controller_tokens, Architecte17C.controller_tokens) == (1536, 896)
    assert (Architecte17B.source_limit, Architecte17C.source_limit) == (2400, 1200)


class Recorder(Architecte17C):
    calls = []

    def request(self, text, images, limit, schema=None):
        type(self).calls.append((text, len(images), limit))
        if schema is not None and "advice" in schema.get("properties", {}):
            return '{"advice":"Leave the wall earlier"}'
        return '{"mode":"vlm_only","reason":"semantic"}'


def test_defaut23_taches_etiquetees_annulables_drain_et_refus(make):
    a = make(AgentPhase17C, architect=Recorder())
    a.scene_id16 = 4
    gate = Future()
    blocker = a.pool15.submit(gate.result)
    queued = a._submit17c("synthese", lambda lease: lease.request("t", [], 8))
    job = a.jobs17c[-1]
    assert (job["kind"], job["partie"], job["scene"]) == ("synthese", a.index_partie, 4) and not job["cancel"].is_set()
    a.reinitialiser_partie(observation())
    assert job["cancel"].is_set() and queued.cancelled() and not a.jobs17c
    gate.set_result(None)
    blocker.result(timeout=2)
    Recorder.calls = []
    cap, ops = capacites16a(ARROWS, "", tools(*VIEW))
    lease = Lease17C(Recorder(), job["cancel"])
    with pytest.raises(Cancelled17C):
        lease.request("t", [], 8)
    with pytest.raises(Cancelled17C):
        lease.prepare((jpeg(frame()),), table(), cap, ops, "B", {"camera_centered": False}, None)("", "")
    assert not Recorder.calls and issubclass(Cancelled17C, OSError)
    # A cancelled synthesis stops at once: three guarded proposals, zero request.
    image = jpeg(frame())
    assert synthese17c(lease, (image,)*3, (image,)*7, (), (), cap, ops, VIEW, "T")[0] is None and not Recorder.calls
    a._init13b(observation(), tools(*VIEW))
    a.scene_state16 = "PLAYING"
    pending = Future()
    a.a_venir = (a.index_partie, 1., 1., pending)
    a.macro_prete = object()
    a._activate17c(StubPilot((("ArrowRight",), {"anchor": True})), 5.)
    assert a.a_venir is None and a.macro_prete is None and pending.cancelled() and a.pilot_start16b == 5.
    first = observation(5.)
    a.dernier_temps = 5.
    action = a._step10(first, tools(*VIEW), 0.)
    assert action.meta["phase"] == "autopilot16" and a.origin_auto16 == 5. and a.statistiques["refus"] == 0
    refused = observation(5.2, last_action={"ok": False, "tool": "sequence"})
    a._step10(refused, tools(*VIEW), 0.)
    assert a.statistiques["refus"] == 1
    old = make(AgentPhase17B)
    old.scene_state16 = "PLAYING"
    old.pilot16, old.pilot_start16b = StubPilot((("ArrowRight",), {"anchor": True})), 5.
    old.dernier_temps = 5.
    old._step10(observation(5.), tools(*VIEW), 0.)
    old._step10(observation(5.2, last_action={"ok": False, "tool": "sequence"}), tools(*VIEW), 0.)
    assert old.statistiques["refus"] == 0


def test_defauts24_25_mutation_a_trois_images_et_896_tokens(make):
    cap, ops = capacites16a(ARROWS, "", tools(*VIEW))
    image = jpeg(frame())
    sample = ((image,)*3, (image,)*7, (), (), cap, ops, VIEW, "Test")
    pilot = pilots("def step(frame, api, mem):\n    return 'ArrowUp'")[1]
    frames = tuple(scene(100+10*i) for i in range(4))

    class Old(Architecte17B):
        calls = []

        def request(self, text, images, limit, schema=None):
            type(self).calls.append((text, len(images), limit))
            return '{"mode":"vlm_only","reason":"semantic"}'
    before = make(AgentPhase17B, architect=Old())
    before.architect_type17 = Old
    before._mutation_result17(pilot, (12., .5), frames, sample)
    assert Old.calls[-1][1:] == (5, 1536)
    Recorder.calls = []
    after = make(AgentPhase17C, architect=Recorder())
    result = after._submit17c("mutation", after._mutation17c, pilot, (12., .5), frames, sample).result(timeout=20)
    text, images, limit = Recorder.calls[-1]
    assert result[0] is None and result[1][0]["mode"] == "vlm_only"
    assert (images, limit) == (3, 896) and "SOURCE:\ndef step(frame, api, mem)" in text and "(12.0, 0.5)" in text
    Recorder.calls = []
    # The playbook review is a bounded JSON field: free text was cut at 512 tokens in cycles 1 and 2.
    assert after._submit17c("evo", after._evo17c, frames[-3:], "prior").result(timeout=20) == "Leave the wall earlier"
    assert Recorder.calls[-1][1:] == (3, 512) and '{"advice":"..."}' in Recorder.calls[-1][0]


def test_defaut26_molette_non_redivisee_et_resolution_stable(make):
    controls = "Scroll the wheel to zoom. Click to select."
    before, after = make(AgentPhase17B, controls), make(AgentPhase17C, controls)
    shown = {}
    for a in (before, after):
        plan, action = a._compiler_plan_acteur13b(["u50,60"], *VIEW, ())
        assert action.tool == "scroll" and action.params["x"] == 505*800//1000
        a.actions_vlm12.append(" > ".join(plan))
        shown[a] = a._prompts13b(observation(controls=controls))[1]
    assert "u05,06" in shown[before] and "u50,60" not in shown[before]
    assert "u50,60" in shown[after] and "u05,06" not in shown[after]
    sizes = {before: set(), after: set()}
    for a in (before, after):
        a.scene_state16 = "PLAYING"
        for motion in (.03, .001, .03, .001, .02, .0, .04):
            a.motion17b.extend([motion]*10)
            a.delta16, a.observed_at17b = motion, 30.
            size = a._actor_scale16()
            sizes[a].add(size if a is before else size[0])
    assert sizes[before] == {448, 640} and sizes[after] == {640}


def test_defaut27_evotest_attribution_reelle_et_pilote_mis_en_attente(make):
    idle = pilots("def step(frame, api, mem):\n    return 'ArrowUp'")
    for a, pilot in ((make(AgentPhase17B), idle[0]), (make(AgentPhase17C), idle[1])):
        a.scene_state16 = "PLAYING"
        a.evo16.started = 0.
        a.pilot16 = a.life_pilot17 = pilot
        a.pilot_start16b = 1.
        a.life_macros17c = 0
        a.pilot16 = None                      # handed back without a single macro
        if isinstance(a, AgentPhase17C):
            a.pilot16 = pilot
            a.scene_state16 = "MENU"
            a.dernier_temps = 2.
            a._step10(observation(2.), tools(*VIEW), 0.)
            assert a.pilot16 is None and a.life_pilot17 is None and a.raison15 == ["menu"]
            a.scene_state16 = "PLAYING"
        a._state16(76.4, "GAME_OVER")
        if isinstance(a, AgentPhase17C):
            assert a.revision17.events == [] and a.revision17.pending is None
        else:
            assert a.revision17.events == [{"champion": (76.4, 0.)}]
    # A controller that really played keeps its life, and its mutation is prepared.
    played = make(AgentPhase17C)
    played.scene_state16 = "PLAYING"
    played.evo16.started = 0.
    played.replay17 = object()
    played.pilot16 = played.life_pilot17 = idle[1]
    played.life_macros17c = 6
    played._state16(40., "GAME_OVER")
    assert played.revision17.events == [{"champion": (40., 0.)}] and played.revision17.pending[0] is idle[1]
    assert played.life_pilot17 is None and played.life_macros17c == 0
    # A validated controller that arrives outside play waits, then starts when play resumes.
    fresh = pilots(GRID, Geometrie15((0, 0, 224, 140), (12, 12), True))
    for a, pilot in ((make(AgentPhase17B), fresh[0]), (make(AgentPhase17C), fresh[1])):
        a.scene_state16 = "GAME_OVER"
        a.synth_scene16 = a.scene_id16
        a.futur15 = Future()
        a.futur15.set_result((pilot, [{"valide": True}], 5., "sample"))
        a._synth16(observation(30.), 30., VIEW)
        assert a.pilot16 is None and a.futur15 is None
        a.scene_state16 = "PLAYING"
        a._synth16(observation(31.), 31., VIEW)
        if isinstance(a, AgentPhase17C):
            assert a.pilot16 is pilot and a.life_pilot17 is pilot and a.replay17 == "sample"
            assert pilot.confirm_ticks == 2 and a.lag_frames17c == 0
            assert a.revision17.challenger is None and a.statistiques["architecte_valide15"] == 1
        else:
            assert a.pilot16 is None and a.stage17 is None
    # A staged mutation starts even while an earlier controller still owns the life.
    for a, pair in ((make(AgentPhase17B), fresh), (make(AgentPhase17C), fresh)):
        mutant = pair[0] if isinstance(a, AgentPhase17B) and not isinstance(a, AgentPhase17C) else pair[1]
        a.scene_state16 = "PLAYING"
        a.life_pilot17, a.life_macros17c = idle[1], 9
        a.stage17 = mutant
        a._synth16(observation(40.), 40., VIEW)
        if isinstance(a, AgentPhase17C):
            assert a.pilot16 is mutant and a.revision17.challenger is mutant and a.stage17 is None
        else:
            assert a.pilot16 is None and a.stage17 is mutant


def test_defaut28_capture_synchrone_interception_et_notice(make, monkeypatch):
    a = make(AgentPhase17C)
    monkeypatch.setattr(a.vision_pool15b, "submit", lambda *args: pytest.fail("capture used a worker thread"))
    a.scene_state16 = "PLAYING"
    for i in range(6):
        a._synth16(observation(1+.2*i), 1+.2*i, VIEW)
    assert [round(t, 1) for t, _, _ in a.collecte15b.observations] == [1., 1.2, 1.4, 1.6, 1.8, 2.]
    assert a.futur_capture15b is None
    with pytest.raises(ValueError):
        intercept17((10., 20., 30), (0., 0.), (140, 224))
    assert intercept17c((10., 20., 30), (0., 0.), (140, 224)) == (10., 20.)
    assert intercept17c((10., 20.), (0., 0.), (140, 224)) == (10., 20.)
    row = (10., 20., 50., -25., 9, 99., 20., 15.)
    assert intercept17c(row, (0., 0.), (140, 224)) == intercept17(row, (0., 0.), (140, 224)) == (20., 15.)
    with pytest.raises(ValueError):
        intercept17c((10.,), (0., 0.), (140, 224))
    probe = "def step(frame, api, mem):\n    p = api.predict_intercept(api.fast_movers()[0])\n    return 'ArrowUp' if p[0] > 0 else 'ArrowDown'"
    old, new = pilots(probe)
    for pilot in (old, new):
        pilot.movers = ((10., 20., 30),)
        monkeypatch.setattr(pilot, "observe_motion", lambda *args: None)
    with pytest.raises(SandboxError16, match="Invalid operation"):
        old.plan(frame(), 0.)
    assert new.plan(frame(), 0.)[0] == ("ArrowUp",)
    # The SDK attaches a notice only when skip was played in place of the reply: such a reply moved nothing.
    assert set(NOTICES) == {"decision_timeout", "agent_exception", "unusable_reply", "agent_restarted"}
    assert all("skip was played in its place" in text for text in NOTICES.values())
    tap = Action("sequence", {"steps": [{"keys": ["ArrowUp"], "duration_ms": 90}, {"keys": [], "duration_ms": 50}]})
    assert executed_direction17(None, {"ok": True, "tool": "sequence", "frame": 4}, tap, frame=4) == (0., -1.)
    assert executed_direction17(None, {"ok": True, "tool": "sequence", "frame": 4,
                                       "notice": NOTICES["unusable_reply"]}, tap, frame=4) is None


# ---- Défauts supplémentaires relevés à l'audit --------------------------------------------------------

def test_defaut30_la_boucle_exige_une_absence_de_progres(make):
    old, new = pilots("def step(frame, api, mem):\n    return 'ArrowRight'")
    still = frame()
    for pilot in (old, new):
        for i in range(60):
            pilot.hashes.update(.2*i, 1)
    with pytest.raises(Handoff16, match="loop"):
        old.plan(still, 12.)
    for i in range(12):
        assert new.plan(frame(60+5*i), 12+.2*i)[0] == ("ArrowRight",)
    assert new.fixed and new.progress > 12.
    with pytest.raises(Handoff16, match="loop"):
        for i in range(60):
            new.plan(frame(115), 14.4+.2*i)
    before, after = make(AgentPhase17B), make(AgentPhase17C)
    for a in (before, after):
        a.in_loop16, a.pilot_start16b = True, 0.
        a.pilot16 = types.SimpleNamespace(progress=18.)
    assert before._pilot_loop16b(20.) and not after._pilot_loop16b(20.) and after._pilot_loop16b(28.)
    after.pilot16 = None
    assert "LOOP_DETECTED" in before._prompts13b(observation())[1]
    assert "LOOP_DETECTED" not in after._prompts13b(observation())[1]
    after.effet13b.repetitions = 2
    assert "LOOP_DETECTED" in after._prompts13b(observation())[1]


def test_defaut32_une_transition_reinitialise_la_carte_du_pilote(make):
    a = make(AgentPhase17C)
    a.scene_state16 = "PLAYING"
    a.pilot16 = StubPilot((("ArrowRight",), {"anchor": True}))
    a._live16(observation(10.), 10., VIEW)
    assert a.pilot16.resets == 0
    a.delta16 = .4
    assert a._live16(observation(10.2), 10.2, VIEW).meta["phase"] == "autopilot16" and a.pilot16.resets == 1
    a.delta16 = 0.
    grid = StubPilot((("ArrowUp",), {"anchor": True}), profile=("C0", Sandbox17C(GRID)))
    a.pilot16 = grid
    a.derniere_action10 = Action("sequence", {}, {"phase": "autopilot16"})
    held = observation(10.4, program_left_s=.1, last_action={"ok": True, "tool": "sequence"})
    assert a._live16(held, 10.4, VIEW).meta["phase"] == "autopilot16_continuity" and grid.acked


def test_defaut31_le_candidat_herite_du_temoin_fige_inchange():
    witness = agent_phase14b_code()
    assert hashlib.sha256(witness.encode()).hexdigest() == REF15
    code = code17c(witness)
    assert code.startswith(witness) and MODULES17C[-3:] == ("sandbox17c", "vision17c", "phase17c")
    assert not [line for line in code.splitlines() if line.startswith(("from agent.", "import agent"))]
    module = types.ModuleType("candidat17c_test")
    sys.modules[module.__name__] = module
    try:
        exec(compile(code, "candidat17c_test.py", "exec"), module.__dict__)
        assert module.Agent.__name__ == "AgentPhase17C"
        assert [c.__name__ for c in module.Agent.__mro__[1:4]] == ["AgentPhase17B", "AgentPhase17", "AgentPhase16B"]
    finally:
        del sys.modules[module.__name__]


def test_generalite_aucune_reference_aux_jeux_publics():
    banned = ("asteroid", "blarglike", "cavebots", "cave bots", "off_line", "off line", "off-line")
    for name in ("sandbox17c", "vision17c", "phase17c"):
        text = open(f"agent/{name}.py", encoding="utf8").read().casefold()
        assert not [word for word in banned if word in text], name


def report(scores, *, budget=0, veto=0, macros=5, diagnostics=()):
    episodes = []
    for arm in ("14b-27b", "17c"):
        for seed in gpu17c.GRAINES17C:
            for game in gpu17c.JEUX17C:
                stats = {}
                if arm == "17c":
                    stats = {"compteurs": {"reponses": 10, "macros_strictes": 10, "veto_clic14b": veto},
                             "sse14": [{"strict_complet": True}], "reveils16": ["budget"]*budget,
                             "autopilot_macros": macros, "essais17c": [{"diagnostic": d} for d in diagnostics]}
                episodes.append({"jeu": game, "bras": arm, "graine": seed, "refus_sdk": 0, "stats": stats})
    games = {g: {"bornes": {"14b-27b": [w, w], "17c": [c, c]}} for g, (w, c) in scores.items()}
    mean4 = [sum(v[i] for v in scores.values())/4 for i in (0, 1)]
    mean3 = [sum(v[i] for g, v in scores.items() if g != "off_line")/3 for i in (0, 1)]
    return {"boot_dual_s": 230., "ram_apres_gio": 67., "architecte": {"health_s": 150.},
            "acteur": {"pic_vram_mio": 46000, "cuda_graph_confirmed": True, "cuda_graph_sizes": [1, 2, 4],
                       "prefix_caching": False},
            "live": {"graines": list(gpu17c.GRAINES17C), "episodes": episodes, "comparaison": {
                "complet": True, "par_jeu": games,
                "moyenne_4_jeux": {"bornes": {"14b-27b": [mean4[0]]*2, "17c": [mean4[1]]*2}},
                "moyenne_3_jeux_hors_offline": {"bornes": {"14b-27b": [mean3[0]]*2, "17c": [mean3[1]]*2}}}}}


def test_seuils_17c_cibles_et_audit_zero_defaut():
    good = {"asteroid_capitalist": (.13, .20), "blarglike": (0., .14), "cavebots": (.28, .34), "off_line": (.6, 1.)}
    gates = gpu17c.gates17c(report(good))
    assert gates["succes"] and not gates["seuil_envoi"] and not any(gates["zero_defauts"].values())
    assert gates["jeux_au_moins_egaux"] == list(good)
    near = dict(good, blarglike=(0., 0.))
    gates = gpu17c.gates17c(report(near))
    assert not gates["succes"] and not gates["competitif"]["blarglike"] and not gates["competitif"]["moyenne_4_jeux"]
    gates = gpu17c.gates17c(report(good, budget=1, veto=3, diagnostics=("Forbidden syntax: ListComp",)))
    assert not gates["succes"] and gates["zero_defauts"]["reveils_budget"] == 8
    assert gates["zero_defauts"]["veto_clic"] == 24 and gates["zero_defauts"]["crashs_syntaxe_ou_contrat"] == 8
    assert gpu17c.gates17c(report(good, diagnostics=("Identity checks require None",)))["zero_defauts"]["crashs_syntaxe_ou_contrat"] == 8
    cached = report(good)
    cached["acteur"]["prefix_caching"] = True
    assert not gpu17c.gates17c(cached)["preuves"]["prefix_caching_retire"]
    assert not gpu17c.gates17c(report(good, macros=0))["technique"]["autopilot_blarglike"]
    assert "essais17c=list(getattr(self,'essais17c',()))" in gpu17c.INSTRUMENTATION17C
