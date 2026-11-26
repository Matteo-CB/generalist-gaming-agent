import io
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("gga.protocol")
from gga.protocol import Observation, tools, validate

from agent.phase13b import capacites13b
from agent.phase14b import AgentPhase14B, Menu14B, boutons14b, compiler14b, scene_riche14b


def capacites():
    return capacites13b("Move with WASD or arrow keys. Click the mouse to interact.",
                       "Reach the goal.",tools(1000,1000))


@pytest.mark.parametrize("plan,bouton", [(["c500,650"],"left"),(["r500,650"],"right")])
def test_clic_pur_dure_280_ms(plan,bouton):
    cap,ops=capacites()
    a=compiler14b(plan,cap,ops,1000,1000)
    assert [p["duration_ms"] for p in a.params["steps"]]==[50,80,150]
    assert a.params["steps"][1]["buttons"]==[bouton]
    assert a.params["steps"][2]["buttons"]==[]
    validate(a.tool,a.params,1000,1000)


@pytest.mark.parametrize("plan", [["d"],["ArrowUp"],["d+h750,500"],["d+c750,500"]])
def test_maintien_clavier_ou_clavier_souris_reste_a_800_ms(plan):
    cap,ops=capacites()
    a=compiler14b(plan,cap,ops,1000,1000)
    assert sum(p["duration_ms"] for p in a.params["steps"])==800


def test_demarrage_exige_une_transition_puis_du_mouvement():
    m=Menu14B()
    avant=Image.new("L",(96,60),0)
    apres=Image.new("L",(96,60),160)
    for t in (.2,.4,.6):
        m.observer(avant,0.,t)
    assert m.probable(.6)
    m.enregistrer(["c500,650"],(500,650),avant,.6)
    m.observer(apres,.8,.8)
    assert m.start_macro14b is None
    m.observer(apres,0.,1.)
    assert m.start_macro14b is None
    m.observer(apres,.03,1.2)
    assert m.start_macro14b==("c500,650",)


def test_boutons_et_veto_spatial():
    im=Image.new("RGB",(400,250),(20,20,20))
    d=ImageDraw.Draw(im)
    d.rectangle((142,142,258,176),outline="white",width=4)
    d.text((184,154),"PLAY",fill="white")
    points=boutons14b(im)
    assert 1<=len(points)<=4
    assert any(330<x<680 and 480<y<800 for x,y in points)
    m=Menu14B()
    vue=im.convert("L")
    m.enregistrer(["c500,620"],(500,620),vue,1.)
    m.observer(vue,0.,1.5)
    assert m.veto.refuse((530,640),1.5)
    assert not m.veto.refuse((550,620),1.5)
    assert not m.veto.refuse((500,620),15.)


def test_nouveau_plan_ne_reste_pas_en_attente_d_un_ancien_maintien():
    a=AgentPhase14B(lambda *p,**k: ("",0,0,"stop"))
    cap,ops=capacites()
    a.cap,a.ops12=cap,ops
    a.dernier_plan14b=("ArrowLeft",)
    d=compiler14b(["ArrowRight"],cap,ops,1000,1000)
    g=compiler14b(["ArrowLeft"],cap,ops,1000,1000)
    try:
        assert a._macro_applicable13b(d,["ArrowRight"],.7) is d
        assert a._macro_applicable13b(g,["ArrowLeft"],.7).tool=="skip"
        assert a._macro_applicable13b(g,["ArrowLeft"],.0) is g
    finally:
        a.fermer11()


def test_palette_minimaliste_et_scene_riche():
    minimal=Image.new("RGB",(400,250),"black")
    d=ImageDraw.Draw(minimal)
    d.line((200,0,200,250),fill=(0,180,0),width=4)
    d.rectangle((110,100,128,120),fill="red")
    rng=np.random.default_rng(8)
    riche=Image.fromarray(np.repeat(np.repeat(rng.integers(0,256,(12,16,3),dtype=np.uint8),16,axis=0),16,axis=1))
    assert not scene_riche14b(minimal)
    assert scene_riche14b(riche)


def test_garde_en_boucle_complete_ne_retient_pas_le_plan():
    a=AgentPhase14B(lambda *p,**k: ("",0,0,"stop"))
    im=io.BytesIO()
    Image.new("RGB",(100,100),(40,40,40)).save(im,format="JPEG")
    outils=tools(100,100)
    source=Observation(im.getvalue(),0.,{"controls":"Use arrow keys to move.","width":100,"height":100})
    a._soumettre_acteur13b=Mock(return_value=Future())
    try:
        a._step10(source,outils,0.)
        action=compiler14b(["ArrowRight"],a.cap,a.ops12,100,100)
        assert action
        a.a_venir=None
        a.dernier_plan14b=("ArrowLeft",)
        a.programme_fin13b=1.0
        a.macro_prete=(action,["ArrowRight"],.1,.1)
        t=.2
        courant=Observation(im.getvalue(),t,source.info,program_left_s=.8)
        assert a._step10(courant,outils,t).params==action.params
    finally:
        a.fermer11()


def test_architecte_json_refuse_programmes_et_tranches_invalides(tmp_path,monkeypatch):
    import json
    from evaluation import phase14_architecte as e

    exemple={"primitive":"reflex","avatar_rgb":[1,2,3],"hazard_rgb":[4,5,6],
             "keys":["w","s","a","d"],"tolerance":35}
    assert e.lire_programme_json14(json.dumps(exemple),"reflex")[-1]==35
    for autre in ({**exemple,"code":"import os"},{**exemple,"tolerance":150},{**exemple,"primitive":"grid_bfs"}):
        with pytest.raises(ValueError):
            e.lire_programme_json14(json.dumps(autre),"reflex")
    im=tmp_path/"image.jpg"
    Image.new("RGB",(32,32)).save(im)
    capture={"image":str(im),"controls":"Use WASD"}
    opener=Mock()
    opener.open.return_value=io.StringIO(json.dumps(
        {"choices":[{"message":{"content":json.dumps(exemple)},"finish_reason":"stop"}]}))
    monkeypatch.setattr(e,"build_opener",lambda *a:opener)
    e.proposer14([capture],"reflex","http://127.0.0.1:8080/v1/chat/completions","qwen",thinking=False)
    data=json.loads(opener.open.call_args.args[0].data)
    assert data["chat_template_kwargs"]=={"enable_thinking":False}
    assert data["max_tokens"]==1536
    schema=data["response_format"]["json_schema"]["schema"]
    assert not schema["additionalProperties"] and schema["properties"]["primitive"]["enum"]==["reflex"]
