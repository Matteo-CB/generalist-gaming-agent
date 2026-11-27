import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from agent.autopilot15 import Geometrie15, causaliser15
from agent.phase16a import capacites16a
from agent.phase17 import (
    AgentPhase17, Architecte17, Pilot17, Revision17, executed_direction17, synthese17,
)
from agent.protocole import Action
from agent.sandbox16 import Sandbox16, SandboxError16
from agent.vision16 import cv2
from agent.vision17 import Flow17, HudTrend17, Template17, fast_movers17, intercept17, safe_direction17
from evaluation.phase17_gpu import MTP17, gates17
from gga.protocol import tools
from PIL import Image

from tests.test_phase15b import frame, table
from tests.test_phase16a import jpeg


def test_released_tap_is_attributed_once_to_its_accepted_command():
    tap=Action("sequence",{"steps":[{"keys":["ArrowRight"],"duration_ms":80},
                                   {"keys":[],"duration_ms":50}]})
    receipt={"ok":True,"tool":"sequence","frame":20}
    d=executed_direction17((),receipt,tap,frame=21,previous_frame=20)
    assert d==(1.,0.)
    assert executed_direction17((),receipt,tap,frame=21,previous_frame=21) is None
    assert executed_direction17((),dict(receipt,ok=False),tap) is None
    assert executed_direction17((),dict(receipt,notice="timeout"),tap) is None
    assert executed_direction17((),{"ok":True,"tool":"press_key"},Action("press_key",{"key":"w"}))==(0.,-1.)
    before,after=frame(60),frame(67)
    roles=causaliser15(table(),(before,after)*3,((0,d,1),(2,d,3),(4,d,5)))
    assert roles[0].causal_motion>0


def test_bounded_python_accepts_loops_powers_and_infinity():
    code="""def step(frame, api, mem):
    total = 0
    best = float("inf")
    for i, value in enumerate(range(7)):
        if not bool(i):
            continue
        total += value ** 2
        if total > 5:
            break
    mem["sum"] = total
    return "ArrowRight" if total < best and 1e18 < 1e20 else "wait"
"""
    assert Sandbox16(code).run({}, {}, {})==("ArrowRight", {"sum":14})
    for expr in ("range(65)","9 ** 5","9 ** -1","1e21","__import__('os')","frame.__class__"):
        with pytest.raises(SandboxError16):
            Sandbox16("def step(frame, api, mem):\n    return "+expr).run({}, {}, {})
    with pytest.raises(SandboxError16):
        Sandbox16("def step(frame, api, mem):\n    break")


def test_grid_filters_unknown_and_avatar_and_accepts_ten_ids(monkeypatch):
    cap,_=capacites16a("Use arrow keys.", "", tools(800,600))
    clusters=tuple(replace(c,walkable_hint=(i==1)) for i,c in enumerate(table()))
    geom=Geometrie15((0,0,224,140),(12,12),True)
    script=Sandbox16("def step(frame, api, mem):\n    return api.grid_bfs([], [])")
    p=Pilot17(("C0",script),clusters,geom,{"camera_centered":False},frame(),cap=cap)
    recorded=[]
    monkeypatch.setattr(p,"grid",lambda rgb,a,profile,e:recorded.append(profile) or ("ArrowRight",))
    api=p.bind_api({},frame(),(62,60),{})
    assert api["find_template"]("PLAY")==(62,60)
    assert api["grid_bfs"](["C0","unknown"],["C0","C1","C3",*["other"]*7])==("ArrowRight",)
    assert recorded[0].target_ids==()
    assert recorded[0].wall_ids==("C3",)
    assert recorded[0].move_keys==("ArrowUp","ArrowDown","ArrowLeft","ArrowRight")
    assert api["to_grid"](112,70)=="50,50"
    assert all(len(p)==5 for p in api["find_buttons"]())


def test_vlm_only_abstains_without_repair_or_controller():
    class Abstain(Architecte17):
        def prepare(self,*args):
            return lambda *retry:'{"mode":"vlm_only","reason":"Semantic planning needed"}'
    cap,ops=capacites16a("Use arrow keys.", "", tools(800,600))
    img=jpeg(frame())
    pilot,trials,_=synthese17(Abstain(),(img,)*3,(img,)*7,(),(),cap,ops,(800,600),"Test")
    assert pilot is None and len(trials)==1 and trials[0]["mode"]=="vlm_only"


def test_mirror_and_global_search_after_teleport():
    if cv2 is None:
        pytest.skip("OpenCV required for template ablation")
    g=np.random.default_rng(3)
    patch=g.integers(20,255,size=(24,24),dtype=np.uint8)
    a=np.zeros((100,224),np.uint8)
    b=a.copy()
    a[20:44,22:46]=patch
    b[50:74,155:179]=patch[:,::-1]
    assert Template17(a,(34,32)).find(b)==(166,62)


def test_vision_primitives_remain_bounded():
    assert Flow17.resolution==(160,100) and Flow17.min_area==2
    a=np.zeros((100,160),np.uint8)
    b,c=a.copy(),a.copy()
    a[40:44,40:44]=255
    b[40:44,42:46]=255
    c[40:44,44:48]=255
    assert fast_movers17(a,b,c)
    assert Flow17().objects(a,c,.2) or cv2 is None
    assert intercept17((97,20,20,0), (40,20),(50,100))==(97.,20.)
    assert safe_direction17((20,30),(),(90,30),("Up","Down","Left","Right"))=="Right"
    hud=HudTrend17()
    hud.observe(a)
    c[0:10,0:40]=255
    assert hud.observe(c)>0


def test_actor_menu_cache_and_micro_see():
    agent=AgentPhase17(lambda *args,**kwargs: "")
    try:
        agent.dernier_temps=8.
        agent.menu14b.measure(5.,0.)
        assert not agent._large16()
        agent.sse14.append({"see":"PLAY button"})
        assert agent._large16()
        agent.delta16=.01
        assert not agent._large16()
        assert "green line" not in agent.prompt_acteur13b
        image=Image.new("RGB",(40,30))
        one=agent._actor_messages16(image,"turn 1","fixed","brief")
        two=agent._actor_messages16(image,"turn 2","fixed","brief")
        assert one[0]==two[0] and "turn 1" not in one[0]["content"]
        assert one[-1]["content"][-1]["type"]=="image_url"
    finally:
        agent.fermer11()


def test_evotest_rolls_back_at_65_percent_of_survival():
    trials=Revision17()
    champion=SimpleNamespace(profile=("C1",Sandbox16('def step(frame, api, mem):\n    return "Right"')))
    challenger=SimpleNamespace(profile=("C2",champion.profile[1]))
    assert trials.record(champion,(100.,.2)) is None
    trials.challenger=challenger
    assert trials.record(challenger,(64.9,.3)) is champion
    assert trials.events[-1]["rollback"]


def test_mtp_graph_width_and_disjunctive_calibration_gate():
    assert MTP17==(("mtp3",3,[1,2,4]),)
    cases={"asteroid_capitalist":.13,"blarglike":0.,"cavebots":.30,"off_line":.52}
    raw=lambda a,b:{"bornes":{"17":[a,a],"14b-27b":[b,b]}}
    episodes=[
        {"bras":"17","jeu":game,"graine":seed,"refus_sdk":0,
         "stats":{"compteurs":{"reponses":1,"macros_strictes":1},"sse14":[{"strict_complet":True}]}}
        for game in cases for seed in (18997,61073)
    ]
    games={game:raw(score,score if i<2 else score+.01) for i,(game,score) in enumerate(cases.items())}
    report={"boot_dual_s":359,"ram_apres_gio":109,"acteur":{"pic_vram_mio":87*1024},
         "live":{"episodes":episodes,"comparaison":{"complet":True,"par_jeu":games,
            "moyenne_3_jeux_hors_offline":raw(.143,.148),"moyenne_4_jeux":raw(.2375,.24)}}}
    outcome=gates17(report)
    assert outcome["competitif"]=={"A_hors_off_line":False,"B_global":False,"C_etalonnage":True}
    assert outcome["seuil_envoi"]
    episodes[0]["refus_sdk"]=1
    assert not gates17(report)["seuil_envoi"]

