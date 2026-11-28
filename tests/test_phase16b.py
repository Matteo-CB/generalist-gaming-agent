from concurrent.futures import Future
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gga.protocol import Observation, tools, validate
from agent.autopilot15 import Geometrie15
from agent.phase16a import capacites16a, downward_drift16
from agent.phase16b import (
    AgentPhase16B, Decision16B, Pilot16B, compile_pilot16b, directions16b, read16b, schema16b, to_grid16b,
)
from agent.sandbox16 import Sandbox16, SandboxError16
from evaluation.phase16b_gpu import MTP16B, gates16b
from tests.test_phase15b import frame, table, TOUCHES
from tests.test_phase16a import jpeg


def test_decision_requires_jump_four_still_frames_and_two_buttons(monkeypatch):
    monkeypatch.setattr("agent.phase16b.boutons14b",lambda image:((500,450),(500,650)))
    d=Decision16B()
    a=np.zeros((160,220,3),np.uint8)
    b=a+240
    d.observe(jpeg(a))
    for i in range(10):
        d.observe(jpeg(b if i%2==0 else a))
        assert not d.should_wake(4,0)
    assert d.observe(jpeg(b))>.22
    for _ in range(3):
        d.observe(jpeg(b))
        assert not d.active
    d.observe(jpeg(b))
    assert d.active
    assert not d.should_wake(2.8,1)
    assert d.should_wake(3,1)
    d.observe(jpeg(a))
    assert not d.active
    monkeypatch.setattr("agent.phase16b.boutons14b",lambda image:((500,550),))
    for _ in range(4):
        d.observe(jpeg(a))
    assert not d.active


def test_visually_moving_menu_label_keeps_448():
    a=AgentPhase16B(lambda *args,**kw: ('{"plan":["wait"],"see":"PLAY button"}',0,0,"stop"))
    try:
        a.dernier_temps=8.
        a.sse14.append({"see":"PLAY button"})
        a.scene_state16="MENU"
        im=np.zeros((720,1200,3),np.uint8)
        a._observe16(Observation(jpeg(im),7.8,{}),7.8)
        im[:]=255
        o=Observation(jpeg(im),8.,{})
        a._observe16(o,8.)
        assert a.delta16>=.004
        assert a.scene_state16=="PLAYING"
        assert not a._large16()
        assert max(a._actor_image16(o.image,None,(1200,720),False,a._large16()).size)==448
        a.menu14b.measure(8.2,0.)
        a.menu14b.measure(10.2,0.)
        a.delta16=0.
        a.dernier_temps=10.2
        assert a._large16()
        assert max(a._actor_image16(o.image,None,(1200,720),False,a._large16()).size)==896
    finally:
        a.fermer11()


def test_sse_dispatch_before_micro_grounding():
    signal=Future()
    def event(content):
        return ("data: "+json.dumps({"choices":[{"delta":{"content":content}}]})+"\n").encode()
    class Stream:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def __iter__(self):
            yield event('{"plan":["ArrowRight"]')
            yield b"\n"
            assert signal.done() and json.loads(signal.result()[0])["see"]==""
            yield event(',"see":"blue on line"}')
            yield b"\n"
            yield b"data: [DONE]\n"
            yield b"\n"
    a=AgentPhase16B(lambda *args,**kw:None)
    try:
        a.vlm=SimpleNamespace(url="http://127.0.0.1:19010/v1/chat/completions",
                              opener=SimpleNamespace(open=lambda *args,**kw:Stream()))
        cap,ops=capacites16a("Use the arrow keys.","",tools(800,600))
        schema=schema16b(cap,ops)["json_schema"]["schema"]
        assert list(schema["properties"])==["plan","see"]
        assert schema["properties"]["see"]["maxLength"]==24
        assert read16b(json.dumps({"plan":["wait"],"see":"x"*25}),"stop")==("",[])
        metrics=[]
        a._stream16(signal,jpeg(),None,(1200,720),False,"","","",schema,large=False,measurements=metrics)
        assert metrics[0]["strict_complet"] and metrics[0]["see"]=="blue on line"
    finally:
        a.fermer11()


def test_tactical_coach_stays_on_qwen_when_pilot_idle(monkeypatch):
    calls=[]
    def qwen(*args,**kw):
        calls.append(("qwen",kw.get("coach")))
        return "STATE: PLAYING",0,0,"stop"
    class Inkling:
        def request(self,*args): pytest.fail("tactical coach used Inkling")
    a=AgentPhase16B(qwen,Inkling())
    try:
        j=jpeg()
        a.recent16.extend((j,j))
        monkeypatch.setattr(a,"_prompts13b",lambda obs:("",""))
        a.systeme_coach13b="tactical"
        a.stream_task16=Future()
        assert not a._coach13b(Observation(j,20,{}),20,20,1.)
        a.stream_task16.set_result(None)
        assert a._coach13b(Observation(j,20,{}),20,20,1.)
        a.coach_venir[-1].result(timeout=2)
        assert calls==[("qwen",True)]
        assert a.next_coach16==40
        a.coach_venir=None
        a.pilot16=object()
        assert not a._coach13b(Observation(j,40,{}),40,40,1.)
    finally:
        a.fermer11()


def test_python_collections_none_and_bounds():
    script="""def step(frame, api, mem):
    d = {'cmd':'up'}
    snapshot = d.copy()
    result = []
    if snapshot.get('missing') is None:
        for key, value in snapshot.items():
            result.append(value)
    extra = snapshot.keys()
    tail = extra.copy() if False else ['down']
    result.extend(tail)
    limit = 1e9
    return result.copy()
"""
    actions,_=Sandbox16(script).run({}, {}, {})
    assert actions==("up","down")
    for source in ("return frame.__class__","import os","return eval('2')","return [].append('x')"):
        with pytest.raises(SandboxError16):
            Sandbox16("def step(frame, api, mem): "+source)
    with pytest.raises(SandboxError16,match="size"):
        Sandbox16("def step(frame, api, mem):\n    a=[0,1,2,3,4,5,6,7,8]\n    a.extend(a)\n    return a").run({}, {}, {})


@pytest.mark.parametrize(("controls","keys"),[("Use the arrow keys.",TOUCHES),("Use WASD.",("w","s","a","d"))])
@pytest.mark.parametrize("argument",["",", keys=['up','down','left','right']"])
def test_grid_aliases_and_walkable_origin(controls,keys,argument,monkeypatch):
    # The 8 ms production budget is unchanged. A frozen clock keeps this logic test independent of CPU speed.
    monkeypatch.setattr("agent.sandbox16.perf_counter",lambda:0.)
    cap,ops=capacites16a(controls,"",tools(800,600))
    assert directions16b(cap)==keys
    program=Sandbox16("def step(frame, api, mem):\n    return api.grid_bfs([], ['C1','C3']"+argument+")")
    profile=("C0",program)
    rgb=frame()
    geometry=Geometrie15((0,0,224,140),(10.,10.),True)
    pilot=Pilot16B(profile,table(),geometry,{"camera_centered":False},rgb,cap=cap)
    plan,evidence=pilot.plan(rgb,0.,dry=True)
    assert evidence["trajet_bfs"] and set(plan)<=set(keys)
    assert all(x.wall_ids==("C3",) for x in pilot.grid_cache16b.values())
    validate("sequence",compile_pilot16b(profile,plan,cap,ops,800,600).params,800,600)


def test_pointer_and_direction_compile_together():
    cap,ops=capacites16a("Use WASD. Move and click the mouse.","",tools(800,600))
    assert to_grid16b(-1,600,800,600)=="00,99"
    profile=("C0",Sandbox16("def step(frame, api, mem): return 'right+h'+api.to_grid(40,30)"))
    rgb=frame()
    p=Pilot16B(profile,table(),None,{"camera_centered":False},rgb,cap=cap)
    plan,_=p.plan(rgb,0,dry=True)
    action=compile_pilot16b(profile,plan,cap,ops,800,600)
    step=action.params["steps"][0]
    assert step["keys"]==["d"] and step["buttons"]==["left"] and step["duration_ms"]==320
    assert "x" in step and "y" in step
    validate(action.tool,action.params,800,600)


def test_gate_coach_requires_zero_errors():
    assert MTP16B==(("mtp3",3,[1,2]),)
    games=("asteroid_capitalist","blarglike","cavebots","off_line")
    rows=[{"jeu":j,"bras":"16b","refus_sdk":0,
           "stats":{"compteurs":{"reponses":1,"macros_strictes":1},"sse14":[{"strict_complet":True}],
                    "acteur_ms":[234]}} for j in games for _ in range(2)]
    comparison={"complet":True,"par_jeu":{j:{"bornes":{"16b":[v,v]}} for j,v in zip(games,(.16,.01,.34,.56))},
                "moyenne_3_jeux_hors_offline":{"bornes":{"16b":[.17,.17]}}}
    r={"live":{"episodes":rows,"comparaison":comparison},"boot_dual_s":239.,"ram_apres_gio":99.,
       "acteur":{"pic_vram_mio":70000}}
    assert gates16b(r)["seuil_envoi"]
    rows[0]["stats"]["compteurs"]["coach_erreurs"]=1
    assert not gates16b(r)["seuil_envoi"]


def test_scene_features_serialize_numpy_motion_votes():
    cluster=replace(table()[0],causal_motion=.5)
    before=frame()
    after=np.roll(before,3,axis=0)
    feature=downward_drift16((cluster,),[(before,None,after)]*3)
    assert json.dumps({"falling":feature})=='{"falling": true}'
