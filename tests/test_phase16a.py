from dataclasses import replace
from concurrent.futures import Future
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
from gga.protocol import Observation, tools, validate

from agent.autopilot15 import Programme15
from agent.phase16a import (
    AgentPhase16A, Decision16, EvoTest16, Pilot16, capacites16a, compile_pilot16, read16, schema16a, wheel16,
)
from agent.sandbox16 import Handoff16, Sandbox16, SandboxError16
from agent.vision16 import Flow16, Loop16, Template16, causal_scene16, direction16, shift16, view16
from evaluation.phase16a_gpu import MTP16, gates16
from tests.test_phase15b import frame, table, TOUCHES


def jpeg(rgb=None):
    if rgb is None:
        rgb=np.zeros((720,1200,3),np.uint8)
    output=io.BytesIO()
    Image.fromarray(rgb).save(output,"JPEG")
    return output.getvalue()


def test_modele_et_actions_bornees():
    assert MTP16==(("mtp3",3,[1,2,4]),("mtp1",1,[1,2]))
    assert view16(jpeg()).size==(448,269)
    assert view16(jpeg(),True,(640,400),(1200,720),decision=True).size==(896,538)
    cap,ops=capacites16a("Use the mouse wheel to scroll. Press ArrowRight.","",tools(800,600))
    assert "u" in ops
    spec=schema16a(cap,ops)["json_schema"]["schema"]
    assert spec["required"]==["plan","s"]
    assert spec["properties"]["s"]["enum"]==["P","M","G","S"]
    assert read16('{"plan":["u00,99"],"s":"S"}',"stop")==("SHOP",["u00,99"])
    result=wheel16(["u00,99"],ops,800,600,())
    validate(result.tool,result.params,800,600)
    assert result.params=={"x":4,"y":597,"dy":-100}
    assert wheel16(["u00,99"],ops,800,600,["Control"]).params["release_inputs"]
    assert wheel16(["u00,99"],{},800,600,()) is None
    _,no_wheel=capacites16a("Use arrow keys.","",tools(800,600))
    assert "u" not in no_wheel


@pytest.mark.parametrize("payload",[
    "import os","return open('x')","return frame.__class__","return api.read()",
    "while True: pass","return eval('2')","return ''.join([])","return step(frame,api,mem)",
    "for frame in [1,2]: pass","x=[]; x[0]=2","return [x for x in [1,2]]",
])
def test_sandbox_canaux_interdits(payload):
    with pytest.raises(SandboxError16):
        Sandbox16("def step(frame, api, mem):\n    "+payload)


def test_python_borne_et_memoire_transactionnelle():
    s=Sandbox16("def step(frame, api, mem):\n"
                "    seen=api.find_template()\n"
                "    for i in (1,2):\n"
                "        mem['x']=seen[0]+i\n"
                "    return ['ArrowRight'] if mem['x'] > 3 else ['ArrowLeft']\n")
    old={"x":0}
    plan,new=s.run({"width":800}, {"find_template":lambda:(10,20)},old)
    assert new=={"x":12} and old=={"x":0} and plan==("ArrowRight",)
    with pytest.raises(SandboxError16,match="budget"):
        s.run({"width":800},{"find_template":lambda:(10.,20.)},old,budget_ms=0.)
    busy="def step(frame, api, mem):\n    for x in (1,2,3,4,5,6,7,8,9,10):\n"
    busy+="        for y in (1,2,3,4,5,6,7,8,9,10):\n            z=x+y\n    return 'ArrowRight'"
    with pytest.raises(SandboxError16,match="budget"):
        Sandbox16(busy).run({}, {}, {})


def test_sandbox_interpolation_et_get_bornes():
    code=("def step(frame, api, mem):\n"
          "    where = api.find_template()\n"
          "    if where is None:\n"
          "        return mem.get('fallback', 'wait')\n"
          "    x,y = where\n"
          "    return 'h'+str(x)+f',{y}'")
    program=Sandbox16(code)
    assert program.run({}, {"find_template":lambda:(20,30)}, {})[0]=="h20,30"
    assert program.run({}, {"find_template":lambda:None}, {"fallback":"a"})[0]=="a"
    with pytest.raises(SandboxError16):
        Sandbox16("def step(frame, api, mem): return frame.values()")


def test_template_flow_camera_and_diagonal():
    rng=np.random.default_rng(42)
    a=rng.integers(0,255,(64,96),dtype=np.uint8)
    b=np.roll(a,-3,axis=1)
    assert shift16(a,b)[:2]==(-3.,0.)
    rgb=np.stack([a]*3,axis=-1)
    other=np.stack([b]*3,axis=-1)
    assert causal_scene16([(rgb,(1,0),other)]*4)["camera_centered"]
    assert direction16(("w","d"))==pytest.approx((.7071,-.7071),abs=.0001)
    assert direction16(("ArrowLeft","ArrowRight")) is None
    tracker=Template16(a,(42,32),24)
    assert tracker.find(b)==(39,32)
    flow=Flow16()
    assert flow.objects(a,a,.2,(48,32))==()
    if flow.dis is not None:
        local=np.zeros((64,96),np.uint8)
        patch=rng.integers(40,220,(18,18),dtype=np.uint8)
        local[23:41,25:43]=patch
        changed=np.zeros_like(local)
        changed[23:41,30:48]=patch
        assert any(row[2]>0 for row in flow.objects(local,changed,.2,(57,32)))


def test_decision_et_boucle_de_dix_secondes():
    d=Decision16()
    black=np.zeros((160,220,3),np.uint8)
    white=black+220
    assert d.observe(0.,jpeg(black),"PLAYING")==0
    assert d.observe(.2,jpeg(white),"PLAYING")>.15
    assert not d.active
    d.observe(.9,jpeg(white),"PLAYING")
    assert d.active
    l=Loop16()
    for i in range(60):
        flag=l.update(i*.2,0 if i%2 else 0xff0000)
    assert flag


def test_live_synchrone_et_relachement(monkeypatch):
    cap,ops=capacites16a("Use arrow keys.","",tools(800,600))
    a=AgentPhase16A(lambda *a,**kw: ('{"plan":["ArrowRight"],"s":"P"}',0,0,"stop"))
    try:
        f=frame()
        profile=Programme15("reflex_action","C0",(),(),(),TOUCHES)
        pilot=Pilot16(profile,table(),None,{"camera_centered":False},f)
        a.cap,a.ops12=cap,ops
        a.index_partie=1
        a.pilot16=pilot
        monkeypatch.setattr(pilot,"plan",lambda *a,**kw: (("ArrowRight",),{"anchor":True}))
        obs=Observation(jpeg(f),70.,{"width":800,"height":600},held={"keys":["ArrowRight"]})
        action=a._live16(obs,70.,(800,600))
        assert action.params["steps"][0]["duration_ms"]==320
        a.decision16.active=True
        with pytest.raises(Handoff16,match="decision"):
            a._live16(obs,70.,(800,600))
        monkeypatch.setattr(a,"est_nouvelle_partie",lambda o:False)
        monkeypatch.setattr(a,"_observe16",lambda o,t:None)
        monkeypatch.setattr(a,"_synth16",lambda *a:None)
        action=a._step10(obs,tools(800,600),70.)
        assert action.tool=="wait" and action.params=={"duration_ms":50,"release_inputs":True}
        validate(action.tool,action.params,800,600)
    finally:
        a.fermer11()


def test_champion_challenger_et_coach_sans_blocage():
    e=EvoTest16()
    e.observe(0,"MENU","PLAYING","champion")
    assert e.observe(90,"PLAYING","GAME_OVER","champion")== (True,None)
    e.challenger=True
    e.observe(91,"MENU","PLAYING","challenge")
    assert e.observe(120,"PLAYING","GAME_OVER","challenge")==(True,None)
    e.observe(121,"MENU","PLAYING","challenge")
    assert e.observe(146,"PLAYING","GAME_OVER","challenge")==(True,"champion")
    a=AgentPhase16A(lambda *a,**kw: ('{"plan":["wait"],"s":"P"}',0,0,"stop"))
    try:
        a.coach_venir=(0,0.,Future())
        assert a._acteur_disponible13b()
        assert a.inkling16.url.startswith("http://127.0.0.1:8891/")
    finally:
        a.fermer11()


def test_relais_une_initialisation():
    a=AgentPhase16A(lambda *args,**kw: ('{"plan":["wait"],"s":"P"}',0,0,"stop"))
    try:
        obs=Observation(b"",0.,{"controls":"Use ArrowRight.","width":800,"height":600})
        a.step(obs,tools(800,600))
        assert a.index_partie==1
    finally:
        a.fermer11()


def test_seuils_refusent_mauvaise_latence_et_borne():
    cases=("asteroid_capitalist","blarglike","cavebots","off_line")
    scores=dict(zip(cases,(.162,.03,.34,.62)))
    eps=[{"jeu":game,"bras":"16a","refus_sdk":0,
          "stats":{"compteurs":{"reponses":1,"macros_strictes":1},
                   "sse14":[{"strict_complet":True}],"acteur_ms":[189]}} for game in cases for _ in range(2)]
    comparison={"complet":True,"moyenne_3_jeux_hors_offline":{"bornes":{"16a":[.176,.178]}},
                "par_jeu":{game:{"bornes":{"16a":[score,score]}} for game,score in scores.items()}}
    report={"live":{"episodes":eps,"comparaison":comparison},"boot_dual_s":209.,
            "ram_apres_gio":70.,"acteur":{"pic_vram_mio":48000}}
    assert gates16(report)["seuil_envoi"]
    eps[0]["stats"]["acteur_ms"]=[270,270,270]
    assert not gates16(report)["seuil_envoi"]
