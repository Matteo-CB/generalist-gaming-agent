from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from gga.protocol import Observation, tools, validate

from agent.autopilot15 import Geometrie15
from agent.phase16a import capacites16a
from agent.phase17 import Pilot17
from agent.phase17b import AgentPhase17B
from agent.sandbox16 import Handoff16, Sandbox16
from agent.vision16 import view16
from evaluation.phase17b_gpu import gates17b
from tests.test_phase15b import frame, table
from tests.test_phase16a import jpeg


@pytest.fixture
def agent():
    a = AgentPhase17B(lambda *args, **kwargs: ("", 0, 0, "stop"))
    try:
        yield a
    finally:
        a.fermer11()


@pytest.mark.parametrize("activation", ["synthese", "mutation", "rollback"])
def test_bfs_pilot_ignores_vlm_loop_at_activation(agent, activation, monkeypatch):
    # Production budgets (4 ms sandbox, 8 ms live) are unchanged. Frozen clocks remove the CPU-speed dependence.
    monkeypatch.setattr("agent.sandbox16.perf_counter", lambda: 0.)
    monkeypatch.setattr("agent.phase16b.perf_counter", lambda: 0.)
    viewport = (800,600)
    agent.cap,agent.ops12 = capacites16a("Use arrow keys.", "", tools(*viewport))
    agent.scene_state16 = "PLAYING"
    script = Sandbox16("def step(frame, api, mem):\n    return api.grid_bfs([], [])")
    pilot = Pilot17(("C0",script),table(),Geometrie15((0,0,224,140),(12,12),True),
                    {"camera_centered":False},frame(),cap=agent.cap)
    if activation == "synthese":
        agent.synth_scene16 = agent.scene_id16
        agent.futur15 = Future()
        agent.futur15.set_result((pilot,[],0.,None))
    elif activation == "mutation":
        agent.mutation17 = Future()
        agent.mutation17.set_result((pilot,[],0.))
    else:
        agent.rollback17 = pilot
    agent.loop16.update(10.,1)
    agent.in_loop16 = True
    obs = Observation(jpeg(frame()),20.,{})
    agent._synth16(obs,20.,viewport)
    assert not agent.in_loop16 and not agent.loop16.samples
    assert agent.pilot_start16b == 20.
    assert agent.pilot16.profile == pilot.profile
    agent.in_loop16 = True
    action = agent._live16(obs,20.,viewport)
    assert action.meta["phase"] == "autopilot16"
    validate(action.tool,action.params,*viewport)
    assert not agent._pilot_loop16b(23.99)
    with pytest.raises(Handoff16,match="loop"):
        agent._live16(obs,24.,viewport)


def test_menu_resolution_requires_explicit_evidence_and_two_seconds(agent):
    agent.ops12 = {"c":"click"}
    agent.motion17b.extend([.004]*10)
    agent.menu14b.still_since = 9.
    agent.menu_buttons17 = [(300,500)]
    agent.observed_at17b = 11.
    assert agent._actor_scale16() == 640
    agent.sse14.append({"see":"main menu"})
    agent.observed_at17b = 10.99
    assert agent._actor_scale16() == 640
    agent.observed_at17b = 11.
    assert agent._actor_scale16() == 896
    agent.delta16 = .003
    assert agent._actor_scale16() == 640
    agent.delta16 = 0.
    agent.menu14b.still_since = .2
    agent.menu14b.still_count = 3
    agent.observed_at17b = .6
    assert agent._actor_scale16() == 896


def test_sharp_pointer_images_and_keyboard_parity(agent):
    image = jpeg(np.full((960,1200,3),60,np.uint8))
    agent.ops12 = {"c":"click"}
    agent.motion17b.extend([.014]*10)
    slow = agent._actor_image16(image,(100,200),(1200,960),True,agent._actor_scale16())
    assert slow.size == (640,512)
    agent.motion17b.extend([.015]*10)
    fast = agent._actor_image16(image,None,(1200,960),True,agent._actor_scale16())
    assert fast.size == (448,358)
    agent.ops12 = {}
    agent.motion17b.extend([.001]*10)
    keyboard = agent._actor_image16(image,None,(1200,960),False,agent._actor_scale16())
    assert keyboard.tobytes() == view16(image).tobytes()


def test_coach_preserves_short_click_windows_even_with_menu(agent):
    img = jpeg(frame())
    agent.recent16.extend((img,img))
    agent.systeme_coach13b = "Play"
    agent.menu14b.still_since = 20.
    agent.observed_at17b = 25.
    agent.sse14.append({"see":"main menu"})
    obs = Observation(img,25.,{})
    assert agent._large16()
    assert not agent._coach13b(obs,24.99,24.99,1.)
    assert not agent._coach13b(obs,25.,25.,.28)
    assert agent._coach13b(obs,25.,25.,.55)
    assert agent.next_coach16 == 50.


def test_architect_calibrates_abstention(agent):
    prompt = agent.inkling16.controller_instructions("Context",SimpleNamespace(cles={}),["c"],None)
    assert "An abstention is a good outcome." not in prompt
    assert "Reserve vlm_only for title screens" in prompt
    assert "mobile avatar or navigable grid" in prompt


def test_calibration_gate_uses_fixed_threshold_and_two_matches():
    scores={"asteroid_capitalist":(.14,.13),"blarglike":(0.,0.),
            "cavebots":(.18,.20),"off_line":(.76,.88)}
    def bounds(a,b):
        return {"bornes":{"17b":[a,a],"14b-27b":[b,b]}}
    episodes=[
        {"bras":"17b","jeu":game,"graine":seed,"refus_sdk":0,
         "stats":{"compteurs":{"reponses":1,"macros_strictes":1},"sse14":[{"strict_complet":True}]}}
        for game in scores for seed in (18997,61073)
    ]
    comparison={
        "complet":True,"par_jeu":{game:bounds(*s) for game,s in scores.items()},
        "moyenne_3_jeux_hors_offline":bounds(.1067,.11),"moyenne_4_jeux":bounds(.270,.3025),
    }
    report={"boot_dual_s":359,"ram_apres_gio":109,"acteur":{"pic_vram_mio":87*1024},
            "live":{"episodes":episodes,"comparaison":comparison}}
    result = gates17b(report)
    assert result["competitif"] == {"A_hors_off_line":False,"B_global":True,"C_etalonnage":False}
    assert result["seuil_envoi"]
    comparison["par_jeu"]["blarglike"] = bounds(0.,.01)
    assert not gates17b(report)["seuil_envoi"]
    comparison["par_jeu"]["blarglike"] = bounds(0.,0.)
    episodes[0]["stats"]["compteurs"]["coach_erreurs"] = 1
    assert not gates17b(report)["seuil_envoi"]
