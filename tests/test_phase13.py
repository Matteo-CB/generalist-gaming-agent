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

from agent.phase13 import (AgentPhase13,BENIGN13,HOSTILE13,TURN13,ClientQwen13,Regime13,Vies13,SYNTAXE_PLAN13,
                           boucle13,capacites13,compiler13,mouvement_regional13,repos_sans_entrees13,vision13)
from evaluation.score_public_phase13 import ScoreCave13
from notebooks.generer_phase13 import agent_phase13_code
from outils.sglang_phase13 import evincer13


def test_drag_deux_points_clavier_en_continu():
    cap=capacites13("Use w and mouse drag.",tools(1000,1000))
    a,_=compiler13(["w+d100,200>900,700"],cap,1000,1000,BENIGN13,800)
    pas=a.params["steps"]
    assert [(p["x"],p["y"],p["buttons"]) for p in pas]==[
        (100,200,[]),(100,200,["left"]),(900,700,["left"]),(900,700,[])]
    assert pas[-1]["keys"]==["w"]
    assert pas[-1]["duration_ms"]>0
    validate(a.tool,a.params,1000,1000)


def test_touches_schema_et_tap_discret():
    cap=capacites13("Press 9, Escape, Shift or Tab.",tools(100,100))
    a,_=compiler13(["9","Escape","Shift","Tab"],cap,100,100,TURN13,800)
    p=a.params["steps"]
    assert [s["keys"] for s in p[::2]]==[["9"],["Escape"],["Shift"],["Tab"]]
    assert all(s["duration_ms"]==90 for s in p[::2])
    assert all(s["keys"]==[] for s in p[1::2])
    enum=ToolSpec("press_key","",{"properties":{"key":{"enum":["9"]}}})
    restreint=capacites13("9 or Escape",[enum])
    assert compiler13(["9"],restreint,100,100,TURN13,400)[0].tool=="press_key"
    assert compiler13(["Escape"],restreint,100,100,TURN13,400)[0] is None


def test_regimes_dependent_du_mouvement_sans_action():
    for amplitude,attendu in [(0.0,TURN13),(.01,BENIGN13),(.04,HOSTILE13)]:
        r=Regime13()
        for _ in range(8):
            assert r.observer(.2,False)==BENIGN13
        for _ in range(3):
            resultat=r.observer(amplitude,True)
        assert resultat==attendu


def test_repos_exclut_un_tap_recemment_applique_et_detecte_le_mouvement_local():
    assert repos_sans_entrees13(Observation(b"",0.2,last_action={"tool":"skip"}))
    assert not repos_sans_entrees13(Observation(b"",0.2,last_action={"tool":"sequence"}))
    assert not repos_sans_entrees13(Observation(b"",0.2,program=[{"keys":["w"]}]))
    im=Image.new("RGB",(160,100))
    change=im.copy()
    change.paste((0,255,0),(40,25,46,31))
    assert mouvement_regional13(im,im)==0
    assert mouvement_regional13(im,change)>=.014


def test_client_thinking_et_prefixe_et_deux_images():
    q=ClientQwen13()
    q.opener=Mock()
    q.opener.open.return_value=io.StringIO('{"choices":[{"message":{"content":"ok"}}]}')
    img=Image.new("RGB",(16,16))
    q((img,img),"IN_FLIGHT: w",stable="VERIFIED_CONTROLS\nPlaybook",systeme="fixed",thinking=True,tokens=160)
    contenu=json.loads(q.opener.open.call_args.args[0].data)
    assert contenu["chat_template_kwargs"]["enable_thinking"] is True
    assert contenu["max_tokens"]==160
    assert contenu["custom_params"]=={"thinking_budget":32}
    assert contenu["response_format"]["type"]=="json_schema"
    assert contenu["messages"][0]["content"]=="fixed"
    aspects=contenu["messages"][1]["content"]
    assert aspects[0]["text"].startswith("VERIFIED_CONTROLS\nPlaybook\nIN_FLIGHT:")
    assert [v["type"] for v in aspects]==["text","image_url","image_url"]


def test_acteur_choisit_le_budget_du_regime():
    a=AgentPhase13(lambda *args,**kwargs: None)
    a.executant=Mock()
    a.executant.submit.side_effect=lambda *args,**kwargs: Future()
    img=io.BytesIO()
    Image.new("RGB",(80,50)).save(img,format="JPEG")
    try:
        a._step10(Observation(img.getvalue(),0,info={"width":80,"height":50,"controls":"Use Tab."}),tools(80,50),0.)
        initial=a.executant.submit.call_args.args
        assert initial[-2:]==(False,76)
        a.a_venir=None
        a.regime13.regime=TURN13
        a.etat_semantique="PLAYING"
        a._step10(Observation(img.getvalue(),.2,info={"width":80,"height":50,"controls":"Use Tab."}),tools(80,50),.2)
        nouveau=a.executant.submit.call_args.args
        assert nouveau[-2:]==(True,160)
        assert initial[4]==nouveau[4]
    finally:
        a.fermer11()


def test_continuite_sans_repetition_clic():
    cap=capacites13("Press w and click.",tools(1000,1000))
    a,s=compiler13(["w+c500,500","w+c500,500"],cap,1000,1000,HOSTILE13,800)
    assert sum(e["buttons"]==["left"] for e in a.params["steps"])==1
    assert a.params["steps"][-1]["keys"]==["w"]
    assert boucle13([s]*4)
    assert not boucle13([()]*4)


def test_actions_nommees_restent_strictement_legales():
    cap=capacites13("Press R to restart and use the mouse.",tools(1000,1000))
    action,_=compiler13(["Press R to restart", "left-click (650,400)"],cap,1000,1000,TURN13,600)
    assert action.params["steps"][0]["keys"]==["r"]
    assert {"left"}==set(action.params["steps"][-2]["buttons"])
    assert action.params["steps"][-2]["x"]==650
    assert compiler13(["launch helper"],cap,1000,1000,TURN13,400)[0] is None
    assert re.fullmatch(SYNTAXE_PLAN13,"w+d100,200>900,700 > 250ms")
    assert not re.fullmatch(SYNTAXE_PLAN13,"Click Play button")
    libre=capacites13("Press any key to begin. Use arrow keys to move.",tools(1000,1000))
    a,_=compiler13(["Press a key to start the game", "Move down to the stairs"],libre,1000,1000,TURN13,600)
    assert a.params["steps"][2]["keys"]==["ArrowDown"]


def test_images_nettes_aux_dimensions_attendues():
    buf=io.BytesIO()
    Image.new("RGB",(800,450),(40,40,40)).save(buf,format="JPEG")
    precedent=io.BytesIO()
    Image.new("RGB",(800,450),(20,20,20)).save(precedent,format="JPEG")
    a,b=vision13(buf.getvalue(),precedent.getvalue(),512,None)
    assert a.size==b.size==(512,288)
    assert b.getpixel((222,123))==(40,40,40)
    assert len(vision13(buf.getvalue(),buf.getvalue(),512,None))==1


def test_rollback_apres_deux_vies_courtes():
    v=Vies13()
    for debut,fin in [(0,10),(12,16),(18,22)]:
        v.transition("PLAYING",debut,{})
        retour=v.transition("GAME_OVER",fin,{"STRATEGY":str(debut)})
    assert retour=={"STRATEGY":"0"}
    assert v.survies==[10,4,4]


def test_evince_gpu_et_drafter_seulement(tmp_path):
    paths=[tmp_path/n for n in ("model-00001.safetensors","model-plefp8-00001.safetensors","draft-00001.safetensors")]
    for p in paths:
        p.write_bytes(b"data")
    f=Mock()
    os_api=SimpleNamespace(posix_fadvise=f,POSIX_FADV_DONTNEED=4)
    assert evincer13(paths,os_api)=={"shards":2,"octets":8,"erreurs":[]}
    assert [args.args[1:] for args in f.call_args_list]==[(0,0,4),(0,0,4)]


def test_cavebots_enveloppe_et_isolement_du_code_qualifie():
    c=ScoreCave13()
    for t,a in [(0,False),(.2,True),(2.3,True)]:
        c.observer(t,a)
    regles={"metric":"survival_seconds","reference":600}
    rapport=c.rapport(regles,2.4)
    assert rapport["raw"]==2
    c.observer(2.5,False)
    assert c.rapport(regles,2.6)["raw_bounds"]==[2,600]
    code=agent_phase13_code()
    assert "evaluation.score_public_phase13" not in code
    assert "hud_cave13" not in code
