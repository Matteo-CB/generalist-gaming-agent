import io
import json
import re
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
from gga.protocol import Observation, ToolSpec, tools, validate

from agent.phase13b import (AgentPhase13B, ClientQwen13B, Effet13B, capacites13b, compiler13b,
                            schema13b, syntaxe13b, vision13b)
from notebooks.generer_phase13 import agent_phase13b_code
from evaluation import phase13_gpu as banc_gpu


def make_cap(controls="Arrow keys move. Use WASD and the mouse to aim, click and drag."):
    return capacites13b(controls, "Reach the goal.", tools(1000,1000))


def test_schema_depends_on_declared_keys_and_pointer():
    k=ToolSpec("press_key","",{"properties":{"key":{"enum":["ArrowRight","2"]}}})
    # For a restricted keyboard contract, the enum determines the action grammar.
    cap,ops=capacites13b("Use ArrowRight, Space and 2.", "", [k])
    assert set(cap.cles.values())=={"ArrowRight","2"}
    assert not ops
    rule=re.compile(syntaxe13b(cap,ops))
    assert rule.fullmatch("ArrowRight+2")
    assert not rule.fullmatch("Space")
    assert not rule.fullmatch("c500,500")
    assert not rule.fullmatch("ArrowRight > 100ms")
    cap2,ops2=make_cap()
    rule2=re.compile(syntaxe13b(cap2,ops2))
    assert rule2.fullmatch("d+h750,500")
    assert rule2.fullmatch("d100,300>700,850")
    assert not rule2.fullmatch("Click Play button")
    assert not rule2.fullmatch("m1000,500")
    assert schema13b(cap,ops)!=schema13b(cap2,ops2)
    assert schema13b(cap,ops)["json_schema"]["schema"]["properties"]["see"]["maxLength"]==32
    liste,_=make_cap("Use arrow keys to move. Press Q, W, E or R to interact.")
    assert {"q","w","e","r"}.issubset(liste.cles.values())


def test_repeated_taps_insert_release_and_other_keys_are_distinct():
    cap,ops=make_cap()
    act=compiler13b(["ArrowDown","ArrowDown","ArrowRight"],cap,ops,1000,1000)
    steps=act.params["steps"]
    assert [(p["keys"],p["duration_ms"]) for p in steps]==[
        (["ArrowDown"],100),([],50),(["ArrowDown"],100),(["ArrowRight"],100),([],0)]
    premier=compiler13b(["ArrowDown","ArrowRight"],cap,ops,1000,1000,held=["ArrowDown"])
    assert premier.params["steps"][0]["duration_ms"]==50
    validate(act.tool,act.params,1000,1000)


def test_single_input_keeps_hold_and_continue_preserves_it():
    cap,ops=make_cap()
    act=compiler13b(["d+h750,500"],cap,ops,1000,1000,held=["d"])
    assert act.params["steps"]==[{"keys":["d"],"buttons":["left"],"x":750,"y":500,"duration_ms":800}]
    assert compiler13b(["continue"],cap,ops,1000,1000).tool=="skip"
    clic=compiler13b(["w+c500,500"],cap,ops,1000,1000)
    assert sum(s["duration_ms"] for s in clic.params["steps"] if s["buttons"])==80
    assert clic.params["steps"][-1]["keys"]==["w"]
    assert compiler13b(["wait","d"],cap,ops,1000,1000) is None


def test_drag_moves_between_two_points_while_held():
    cap,ops=make_cap()
    action=compiler13b(["w+d100,200>700,900"],cap,ops,1000,1000)
    steps=action.params["steps"]
    assert [(p["x"],p["y"],p["buttons"]) for p in steps]==[
        (100,200,[]),(100,200,["left"]),(700,900,["left"]),(700,900,[])]
    assert steps[-1]["keys"]==["w"]
    validate(action.tool,action.params,1000,1000)


def test_feedback_does_not_label_a_delayed_change_as_a_wall():
    im=Image.new("L",(64,40)); moved=im.copy()
    moved.paste(255,(0,0,16,20))
    f=Effet13B()
    f.emettre(["ArrowDown"],im,1.)
    f.observer(im,1.2); assert f.texte()=="LAST: unknown"
    f.observer(im,1.4); assert "NO_EFFECT" in f.texte() and "AVOID_NOW" not in f.texte()
    f.emettre(["ArrowDown"],im,2.); f.observer(im,2.4)
    assert "AVOID_NOW: ArrowDown" in f.texte()
    f.emettre(["ArrowRight"],im,3.); f.observer(moved,3.2)
    assert "moved 12.5%" in f.texte() and "AVOID_NOW" not in f.texte()


def test_single_frame_prefix_then_state_and_image_at_end():
    q=ClientQwen13B()
    q.opener=Mock()
    q.opener.open.return_value=io.StringIO('{"choices":[{"message":{"content":"ok"}}]}')
    buf=io.BytesIO()
    Image.new("RGB",(320,200),(20,30,40)).save(buf,format="JPEG")
    img=vision13b(buf.getvalue())
    assert img.size==(640,400)
    assert img.getpixel((200,200))==(20,30,40)
    cap,ops=make_cap()
    q(img,"IN_FLIGHT: ArrowUp\nLAST: unknown\nRecent: none",systeme="fixed",
      stable="VERIFIED_CONTROLS: w\nPlaybook: move",schema=schema13b(cap,ops))
    payload=json.loads(q.opener.open.call_args.args[0].data)
    assert payload["chat_template_kwargs"]=={"enable_thinking":False}
    assert payload["messages"][0]["content"]=="fixed"
    user=payload["messages"][1]["content"]
    assert [part["type"] for part in user]==["text","image_url"]
    assert user[0]["text"].startswith("VERIFIED_CONTROLS: w\nPlaybook: move\nIN_FLIGHT:")
    assert payload["response_format"]["type"]=="json_schema"


def test_prefix_compiled_once_per_game_and_reset():
    a=AgentPhase13B(lambda *args,**kwargs: None)
    real=a.executant
    ex=Mock()
    ex.submit.side_effect=lambda *args,**kwargs: Future()
    a.executant=ex
    buf=io.BytesIO()
    Image.new("RGB",(64,40)).save(buf,format="JPEG")
    try:
        for t in (0.,.2):
            a._step10(Observation(buf.getvalue(),t,{"controls":"Use arrow keys.","width":64,"height":40}),tools(64,40),t)
            args=ex.submit.call_args.args
            if t==0:
                system,schema=args[-2:]
            else:
                assert args[-2]==system and args[-1] is schema
            a.a_venir=None
        a._step10(Observation(buf.getvalue(),0.,{"controls":"Click the button.","width":64,"height":40}),tools(64,40),1.)
        assert a.schema13b is not schema and a.effet13b.texte()=="LAST: unknown"
        source=agent_phase13b_code()
        assert "class Regime13" not in source
        assert "floor_max" not in source and "hud_cave13" not in source
    finally:
        a.executant=real
        a.fermer11()


def test_executer_le_banc_garde_les_trois_identifiants_entiers(monkeypatch,tmp_path):
    essais=[]
    def jouer(jeu,graine,path,log):
        assert path.is_file()
        essais.append((jeu,graine,path.stem))
        return {"jeu":jeu,"graine":graine,"dernier_t_s":89.8,
                "score_local":{"normalized_bounds":[.1,.1]},"stats":{}}
    monkeypatch.setattr(banc_gpu,"score_ep13",jouer)
    monkeypatch.setattr(banc_gpu,"installer_lecteurs13",lambda *a,**k: None)
    monkeypatch.setattr(banc_gpu,"load_games",lambda: {
        j:SimpleNamespace(id=j,published=True) for j in banc_gpu.JEUX_SCORE13})
    monkeypatch.setattr(banc_gpu,"memoire13",lambda: {})
    monkeypatch.setattr(banc_gpu.subprocess,"check_output",lambda *a,**k: "85000\n")
    ram=SimpleNamespace(mode_actif="mtp",ram13={"apres":{}},demarrage_s=450.)
    codes=dict.fromkeys(("11c","12","13b"),"pass\n")
    banc_gpu.banc13(codes,{},ram,450.,tmp_path,bras=("11c","12","13b"),seuils=lambda r: {})
    assert len(essais)==24 and {a[2] for a in essais}==set(codes)
    p=json.loads((tmp_path/"phase13-gpu.json").read_bytes())
    assert p["comparaison"]["complet"]
