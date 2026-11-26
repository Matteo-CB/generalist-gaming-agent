import json
import io
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("gga.protocol")
from gga.protocol import tools, validate

from agent.phase13b import capacites13b, compiler13b
from agent.phase13c import AgentPhase13C, ClientQwen13C, compiler13c, lire_plan13c, schema13c
from evaluation.phase13c_gpu import seuils13c
from notebooks.generer_phase13 import agent_phase13c_code


def compiler(plan, *, bloque=()):
    cap,ops=capacites13b("Arrow keys and WASD move. Use the mouse to aim, click and drag.", "",
                        tools(1000,1000))
    resultat=compiler13c(plan,cap,ops,1000,1000,bloque=bloque)
    validate(resultat.tool,resultat.params,1000,1000)
    return resultat.params["steps"]


@pytest.mark.parametrize("plan,cles,x,y", [
    (["ArrowRight","h850,300"],["ArrowRight"],850,300),
    (["h850,300","ArrowRight"],["ArrowRight"],850,300),
    (["ArrowDown","ArrowRight","h650,600"],["ArrowDown","ArrowRight"],650,600),
])
def test_fusion_garde_clavier_et_souris_actifs(plan,cles,x,y):
    assert compiler(plan)==[{"keys":cles,"buttons":["left"],"duration_ms":800,"x":x,"y":y}]


@pytest.mark.parametrize("action,maintien", [
    ("m850,300",0), ("c850,300",80), ("r850,300",80), ("d100,200>850,300",200),
])
def test_fusion_preserve_hover_clic_ou_drag(action,maintien):
    pas=compiler(["ArrowRight",action])
    assert all(p["keys"]==["ArrowRight"] for p in pas)
    assert sum(p["duration_ms"] for p in pas)==800
    assert sum(p["duration_ms"] for p in pas if p["buttons"])==maintien


@pytest.mark.parametrize("plan,premiere", [
    (["ArrowLeft","ArrowRight"],"ArrowLeft"),
    (["ArrowLeft","ArrowLeft","ArrowRight","ArrowRight"],"ArrowLeft"),
    (["ArrowUp","ArrowDown"],"ArrowUp"), (["a","d"],"a"), (["w","s"],"w"),
])
def test_anti_zigzag_preserve_la_premiere_direction(plan,premiere):
    assert compiler(plan)==[{"keys":[premiere],"buttons":[],"duration_ms":800}]


def test_zigzag_ignore_la_direction_bloquee():
    pas=compiler(["ArrowLeft","ArrowRight"],bloque=["ArrowLeft"])
    assert pas==[{"keys":["ArrowRight"],"buttons":[],"duration_ms":800}]


def test_taps_repetes_conservent_le_relachement():
    plan=["ArrowDown","ArrowDown","ArrowRight"]
    pas=compiler(plan)
    assert [(p["keys"],p["duration_ms"]) for p in pas]==[
        (["ArrowDown"],100),([],50),(["ArrowDown"],100),(["ArrowRight"],100),([],0)]
    cap,ops=capacites13b("Arrow keys move.", "",tools(1000,1000))
    assert compiler13b(plan,cap,ops,1000,1000).params["steps"]==pas


def test_maintien_final_apres_sequence_discrete():
    pas=compiler(["ArrowDown","ArrowDown","h650,600"])
    assert [p["duration_ms"] for p in pas]==[100,50,100,550]
    assert pas[-1]["buttons"]==["left"]
    conflit=compiler(["ArrowLeft","ArrowRight","h650,600"])
    assert conflit[0]["keys"]==["ArrowLeft"] and conflit[1]["keys"]==["ArrowRight"]
    assert conflit[-1]["duration_ms"]==600


def test_schema_et_limite_de_tokens_de_l_acteur_et_du_coach():
    cap,ops=capacites13b("Arrow keys move.", "",tools(1000,1000))
    schema=schema13c(cap,ops)
    assert schema["json_schema"]["schema"]["properties"]["see"]["maxLength"]==42
    q=ClientQwen13C()
    q.opener=Mock()
    q.opener.open.side_effect=lambda *a,**k: io.StringIO(
        '{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}')
    image=Image.new("RGB",(640,640))
    for coach in (False,True):
        format_reponse=None if coach else schema
        assert q(image,"LAST: unknown",systeme="fixed",stable="Playbook: observe",
                 schema=format_reponse,coach=coach)[-1]=="stop"
        p=json.loads(q.opener.open.call_args.args[0].data)
        assert p["max_tokens"]==96 and p["chat_template_kwargs"]=={"enable_thinking":False}
        assert p.get("response_format")==format_reponse


def test_reponse_stricte_et_troncature_comptee_par_l_acteur():
    valide='{"see":"avatar near left","plan":["ArrowRight"]}'
    assert lire_plan13c(valide,"stop")==("avatar near left",["ArrowRight"])
    for texte,fin in ((valide,"length"),(valide[:-1],"stop"),(valide+"}","stop"),
                      (valide.replace("avatar near left","a"*43),"stop"),('{"plan":["ArrowRight"]}',"stop")):
        assert lire_plan13c(texte,fin)==("",[])
    a=AgentPhase13C(backend=lambda *a,**k: None)
    try:
        from concurrent.futures import Future
        from types import SimpleNamespace
        fini=Future()
        fini.set_result((valide,10,30,"length",350.))
        a.a_venir=(a.index_partie,0.,0.,fini)
        a._plan13b(SimpleNamespace(held={}),.2,.2,1000,1000)
        assert a.statistiques["acteur_tronques"]==1
        assert a.statistiques["macros_strictes"]==0 and a.macro_prete is None
    finally:
        a.fermer11()
    assert agent_phase13c_code().endswith("Agent = AgentPhase13C\n")


def test_fraction_de_cache_informative_et_cache_non_nul_obligatoire():
    graines=(18997,61073)
    jeux={"asteroid_capitalist":.16,"off_line":.98,"blarglike":.09,"cavebots":.20}
    episodes=[{"jeu":j,"graine":g,"bras":"13c","refus_sdk":0,
               "score_local":{"normalized_bounds":[s,s],"floor_max":2},
               "stats":{"compteurs":{"reponses":100,"macros_strictes":99,"acteur_tokens_cache":100,
                                     "acteur_tokens_prompt":600},"acteur_ms":[360.]}}
              for j,s in jeux.items() for g in graines]
    rapport={"episodes":episodes,"graines":graines,"demarrage_notebook_s":460.,"mode":"mtp",
             "http_health":200,"ram_apres":{"memory.current":104.4},
             "comparaison":{"superieur_aux_deux":True,"moyennes_bornees":{"13c":[.36,.36]}}}
    preuve=seuils13c(rapport)
    assert preuve["seuil_envoi"] and preuve["cache_fraction"]<.2 and preuve["acteur_tronques"]==0
    for ep in episodes:
        ep["stats"]["compteurs"]["acteur_tokens_cache"]=0
    assert not seuils13c(rapport)["technique"]
